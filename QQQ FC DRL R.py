import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.ensemble import IsolationForest
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os
import warnings
import copy
warnings.filterwarnings('ignore')

# Dividend in USD per year
QQQ_Div = 0.7157 * 4  # 2.8628
YQQQ_Div = 0.265 * 12  # 3.18
QYLD_Div = 0.165 * 12  # 1.98
TQQQ_Div = 0.19773 * 4  # 0.79092

# Dividend map
DIVIDEND_MAP = {
    'QQQ': QQQ_Div,
    'YQQQ': YQQQ_Div,
    'QYLD': QYLD_Div,
    'TQQQ': TQQQ_Div
}

def set_all_seeds(seed=1126):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def calculate_cvar_proper(returns, confidence_level=0.95):
    """
    Calculate Conditional Value at Risk (CVaR) / Expected Shortfall properly.
    
    CVaR is the expected loss given that the loss exceeds the VaR threshold.
    Formula: CVaR = E[Loss | Loss >= VaR_α]
    
    Parameters:
    - returns: pandas Series or numpy array of returns (NOT losses)
    - confidence_level: float, confidence level (e.g., 0.95 for 95% CVaR)
    
    Returns:
    - CVaR as a positive number representing expected loss percentage
    """
    if len(returns) < 20:
        return np.inf
    
    # Convert returns to losses (negative returns)
    losses = -np.array(returns)
    
    # Calculate VaR at the specified confidence level
    # For 95% confidence, we want the 95th percentile of losses
    var_percentile = confidence_level * 100
    var_threshold = np.percentile(losses, var_percentile)
    
    # Find all losses that exceed (are greater than or equal to) the VaR threshold
    tail_losses = losses[losses >= var_threshold]
    
    if len(tail_losses) == 0:
        return np.inf
    
    # CVaR is the expected value (mean) of these tail losses
    cvar = np.mean(tail_losses)
    
    # Return as positive percentage (already positive since we used losses)
    return max(0, cvar)

def calculate_var_proper(returns, confidence_level=0.95):
    """
    Calculate Value at Risk (VaR) properly.
    
    Parameters:
    - returns: pandas Series or numpy array of returns
    - confidence_level: float, confidence level (e.g., 0.95 for 95% VaR)
    
    Returns:
    - VaR as a positive number representing potential loss percentage
    """
    if len(returns) < 20:
        return np.inf
    
    # Convert returns to losses (negative returns)
    losses = -np.array(returns)
    
    # VaR is the percentile of losses at the confidence level
    var_percentile = confidence_level * 100
    var = np.percentile(losses, var_percentile)
    
    return max(0, var)

class PPOAgent(nn.Module):
    """PPO Actor-Critic Network for portfolio optimization."""
    def __init__(self, input_dim, n_assets, max_stocks, min_stocks, max_weight, device):
        super().__init__()
        set_all_seeds(1126)
        self.device = device
        self.max_stocks = max_stocks
        self.min_stocks = min_stocks
        self.max_weight = max_weight
        
        self.actor = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_assets * 2)
        )
        
        self.critic = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                torch.nn.init.zeros_(module.bias)

    def forward(self, state):
        state = torch.nan_to_num(state, 0.0)
        actor_out = self.actor(state)
        mean, log_std = actor_out.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -20, 2)
        std = torch.exp(log_std)
        
        mean = torch.nan_to_num(mean, 0.0)
        std = torch.nan_to_num(std, 1e-8)
        
        value = self.critic(state)
        return mean, std, value
    
    def get_action(self, state):
        mean, std, _ = self.forward(state)
        dist = torch.distributions.Normal(mean, std)
        raw_weights = dist.rsample()
        
        weights = torch.softmax(raw_weights, dim=-1)
        actual_selection = min(max(self.min_stocks, int(weights.gt(0).sum().item() * 0.8)), self.max_stocks)
        _, top_indices = torch.topk(weights, actual_selection)
        mask = torch.zeros_like(weights)
        mask[top_indices] = 1
        weights = weights * mask
        
        weights = self.project_weights(weights, self.max_weight)
        
        if torch.any(weights > self.max_weight + 1e-6):
            print("Warning: Weights exceed max_weight (%s): %s" % (self.max_weight, weights[weights > self.max_weight + 1e-6]))
        
        return weights, dist.log_prob(raw_weights)
    
    def project_weights(self, weights, max_weight):
        """Project weights to satisfy sum=1 and max_weight constraints (PyTorch)."""
        weights = torch.clamp(weights, 0, max_weight)
        weights_sum = weights.sum()
        
        if weights_sum > 1:
            weights = weights / weights_sum
            weights = torch.clamp(weights, 0, max_weight)
            for _ in range(10):
                weights_sum = weights.sum()
                if abs(weights_sum - 1) < 1e-6:
                    break
                weights = weights / weights_sum
                weights = torch.clamp(weights, 0, max_weight)
        elif weights_sum < 1:
            remaining = 1 - weights_sum
            non_maxed = weights < max_weight - 1e-6
            if non_maxed.sum() > 0:
                weights[non_maxed] += remaining / non_maxed.sum()
                weights = torch.clamp(weights, 0, max_weight)
            weights_sum = weights.sum()
            if weights_sum > 0:
                weights = weights / weights_sum
        
        return weights

class PortfolioOptimizer:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.returns = None
        self.benchmark_returns = None
        self.dividend_map = DIVIDEND_MAP
        
        self.train_start = '2010-01-01'
        self.train_end = '2018-12-31'
        self.val_start = '2019-01-01'
        self.val_end = '2023-12-31'
        self.test_start = '2024-01-01'
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print("Using device: %s" % self.device)
        
        if not self.load_data():
            raise ValueError("Failed to initialize: Data loading failed")

    def to_tensor(self, data):
        """Convert data to PyTorch tensor on the specified device."""
        if isinstance(data, pd.DataFrame):
            return torch.tensor(data.values, dtype=torch.float32, device=self.device)
        elif isinstance(data, np.ndarray):
            return torch.tensor(data, dtype=torch.float32, device=self.device)
        elif isinstance(data, pd.Series):
            return torch.tensor(data.values, dtype=torch.float32, device=self.device)
        return data

    def objective_function(self, weights, returns, target_returns=None, tracking_weight=0.25):
        """Compute the objective function for portfolio optimization."""
        weights = self.to_tensor(weights)
        returns = self.to_tensor(returns)
        
        if target_returns is not None:
            target_returns = self.to_tensor(target_returns)
        
        portfolio_returns = torch.sum(returns * weights, dim=1)
        excess_returns = portfolio_returns - target_returns if target_returns is not None else portfolio_returns
        
        tracking_error = torch.sqrt(torch.mean(excess_returns ** 2) + 1e-8) * torch.sqrt(torch.tensor(252.0, device=self.device))
        mean_excess_return = torch.mean(excess_returns)
        
        return -(-tracking_weight * tracking_error + (1 - tracking_weight) * mean_excess_return)
    
    def project_weights_numpy(self, weights, max_weight, min_stocks=1, min_weight=0.01):
        """Project weights to satisfy sum=1, max_weight, and min_stocks constraints (NumPy)."""
        weights = np.clip(weights, 0, max_weight)
        active_indices = np.argsort(weights)[-min_stocks:]
        weights[active_indices] = np.maximum(weights[active_indices], min_weight)
        weights_sum = weights.sum()
        
        if weights_sum > 1:
            non_active = ~np.isin(np.arange(len(weights)), active_indices)
            if non_active.sum() > 0 and weights[non_active].sum() > 0:
                scale_factor = (1 - weights[active_indices].sum()) / weights[non_active].sum()
                weights[non_active] *= scale_factor
            weights = np.clip(weights, 0, max_weight)
            for _ in range(10):
                weights_sum = weights.sum()
                if abs(weights_sum - 1) < 1e-6:
                    break
                scale_factor = 1 / weights_sum
                weights *= scale_factor
                weights[active_indices] = np.maximum(weights[active_indices], min_weight)
                weights = np.clip(weights, 0, max_weight)
        elif weights_sum < 1:
            remaining = 1 - weights_sum
            non_maxed = weights < max_weight - 1e-6
            if non_maxed.sum() > 0:
                weights[non_maxed] += remaining / non_maxed.sum()
                weights[active_indices] = np.maximum(weights[active_indices], min_weight)
                weights = np.clip(weights, 0, max_weight)
            weights_sum = weights.sum()
            if weights_sum > 0:
                weights /= weights_sum
        
        active_positions = (weights >= min_weight).sum()
        if active_positions < min_stocks:
            print("Warning: project_weights_numpy failed to maintain %d stocks. Forcing adjustment..." % min_stocks)
            weights[active_indices[:min_stocks]] = min_weight
            weights /= weights.sum()
            weights = np.clip(weights, 0, max_weight)
        
        return weights

    def prepare_var_data(self, data, lag):
        """Prepare input-output pairs for VAR model."""
        unfolded = data.unfold(0, lag + 1, 1)
        X = unfolded[:, :, :-1].reshape(unfolded.shape[0], -1)
        y = unfolded[:, :, -1]
        return X, y

    def train_var(self, lag=2, alpha=1.0):
        """Train a VAR model with ridge regularization."""
        try:
            set_all_seeds(1126)
            train_val_data = self.returns.loc[self.train_start:self.val_end]
            train_val_tensor = self.to_tensor(train_val_data)
            X_train_val, y_train_val = self.prepare_var_data(train_val_tensor, lag)
            
            class VARModel(nn.Module):
                def __init__(self, input_dim, lag):
                    super().__init__()
                    set_all_seeds(1126)
                    self.linear = nn.Linear(input_dim * lag, input_dim)
                    self.dropout = nn.Dropout(0.2)
                    
                def forward(self, x):
                    x = self.dropout(x)
                    return self.linear(x)
                
                def ridge_penalty(self):
                    return sum(torch.norm(param, 2) for param in self.parameters())
            
            model = VARModel(train_val_data.shape[1], lag).to(self.device)
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            criterion = nn.MSELoss()
            
            train_dataset = torch.utils.data.TensorDataset(X_train_val, y_train_val)
            train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=False)
            
            best_model = None
            best_loss = float('inf')
            
            print("\nTraining VAR model with ridge penalty on train+val data...")
            for epoch in range(100):
                model.train()
                total_loss = 0
                for batch_X, batch_y in train_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    optimizer.zero_grad()
                    pred = model(batch_X)
                    mse_loss = criterion(pred, batch_y)
                    ridge_loss = alpha * model.ridge_penalty()
                    loss = mse_loss + ridge_loss
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                
                avg_loss = total_loss / len(train_loader)
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_model = copy.deepcopy(model)
                
                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/100, Loss: {avg_loss:.6f}")
            
            return best_model
        
        except Exception as e:
            print(f"Error in VAR model training: {str(e)}")
            return None

    def find_optimal_lag(self, max_lag=3):
        """Find optimal lag for VAR model using BIC."""
        try:
            set_all_seeds(1126)
            train_data = self.to_tensor(self.returns[self.train_start:self.train_end])
            n_samples = len(train_data)
            best_bic = float('inf')
            optimal_lag = 2
            
            print("\nFinding optimal lag using BIC criterion...")
            print(f"Maximum lag considered: {max_lag}")
            
            class SimpleLagModel(nn.Module):
                def __init__(self, lag):
                    super().__init__()
                    self.lag = lag
                    
                def forward(self, x):
                    return torch.mean(x[-self.lag:], dim=0)
    
            for lag in range(1, max_lag + 1):
                model = SimpleLagModel(lag).to(self.device)
                bic_sum = 0
                
                with torch.no_grad():
                    for col in range(train_data.shape[1]):
                        y = train_data[:, col]
                        if len(y) > lag:
                            predictions = torch.zeros_like(y[lag:])
                            for i in range(lag, len(y)):
                                predictions[i-lag] = model(y[i-lag:i])
                            
                            residuals = y[lag:] - predictions
                            n = len(residuals)
                            if n > 0:
                                mse = torch.mean(residuals**2)
                                k = lag + 1
                                log_likelihood = -0.5 * n * (torch.log(mse + 1e-8) + 1 + torch.log(torch.tensor(2 * np.pi)))
                                bic = torch.log(torch.tensor(n)) * k - 2 * log_likelihood
                                bic_sum += bic.item()
                
                print(f"Lag {lag}: BIC = {bic_sum:.2f}")
                if bic_sum < best_bic:
                    best_bic = bic_sum
                    optimal_lag = lag
    
            print(f"\nOptimal lag selected: {optimal_lag}")
            print(f"Best BIC score: {best_bic:.2f}")
            return optimal_lag
    
        except Exception as e:
            print(f"Error in finding optimal lag: {str(e)}")
            return 2

    def compute_var_errors(self, var_model, returns, lag):
        """Compute VAR prediction errors (residuals)."""
        try:
            returns_tensor = self.to_tensor(returns)
            X, y = self.prepare_var_data(returns_tensor, lag)
            with torch.no_grad():
                var_model.eval()
                predictions = var_model(X)
                errors = torch.norm(y - predictions, dim=1)
            return pd.Series(errors.cpu().numpy(), index=returns.index[lag:])
        except Exception as e:
            print(f"Error computing VAR errors: {str(e)}")
            return pd.Series(0.0, index=returns.index)

    def optimize_portfolio_with_drl(self, tracking_weight=0.25, max_weight=0.70, min_weight=0.01, 
                                   contamination=0.01, window_size=25, max_stocks=3, min_stocks=1, episodes=1000):
        """Optimize portfolio using PPO-based DRL with HSI-style rebalancing and VAR feature."""
        set_all_seeds(1126)
        print("\nOptimizing portfolio with Deep Reinforcement Learning...")
        print("Initial tracking weight: %.2f" % tracking_weight)
        print("Maximum weight per stock: %.2f" % max_weight)
        print("Minimum weight per stock: %.2f" % min_weight)
        print("Maximum number of stocks allowed: %d" % max_stocks)
        print("Minimum number of stocks required: %d" % min_stocks)
        print("Training episodes: %d" % episodes)
        print("Contamination factor for anomaly detection: %.2f" % contamination)
        
        if self.returns is None or self.benchmark_returns is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Use full dataset for rebalancing and features
        full_returns = self.returns
        full_benchmark = self.benchmark_returns
        train_returns = self.returns.loc[self.train_start:self.train_end]
        val_returns = self.returns.loc[self.val_start:self.val_end]
        val_benchmark = self.benchmark_returns.loc[self.val_start:self.val_end]
        test_returns = self.returns.loc[self.test_start:]
        test_benchmark = self.benchmark_returns.loc[self.test_start:]
        
        print(f"Data shapes: Full ({full_returns.shape}), Train ({train_returns.shape}), Val ({val_returns.shape}), Test ({test_returns.shape})")
        print(f"Benchmark shapes: Full ({full_benchmark.shape}), Val ({val_benchmark.shape}), Test ({test_benchmark.shape})")
        
        n_assets = len(full_returns.columns)
        if n_assets < min_stocks:
            raise ValueError("Number of assets (%d) is less than min_stocks (%d)" % (n_assets, min_stocks))
        
        full_returns_tensor = self.to_tensor(full_returns)
        full_benchmark_tensor = self.to_tensor(full_benchmark)
        train_returns_tensor = self.to_tensor(train_returns)
        val_returns_tensor = self.to_tensor(val_returns)
        val_benchmark_tensor = self.to_tensor(val_benchmark)
        test_returns_tensor = self.to_tensor(test_returns)
        test_benchmark_tensor = self.to_tensor(test_benchmark)

        # Compute features over full period
        full_features = pd.DataFrame({
            'returns': full_benchmark,
            'rolling_std': full_benchmark.rolling(window=60, min_periods=1).std(),
            'rolling_mean': full_benchmark.rolling(window=60, min_periods=1).mean(),
            'market_vol': full_returns.rolling(window=60, min_periods=1).std().mean(axis=1)
        }).fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # Train VAR model and compute errors
        var_lag = self.find_optimal_lag(max_lag=3)
        var_model = self.train_var(lag=var_lag, alpha=1.0)
        if var_model is not None:
            var_errors = self.compute_var_errors(var_model, self.returns, var_lag)
            full_features['var_error'] = var_errors.reindex(full_features.index, fill_value=0.0)
            print("VAR errors computed and added to features")
        else:
            full_features['var_error'] = 0.0
            print("Warning: VAR model training failed. Using zero var_error.")

        # Anomaly detection
        iso_forest = IsolationForest(contamination=contamination, 
                                    random_state=1126, 
                                    n_estimators=50, 
                                    n_jobs=-1)
        predictions = iso_forest.fit_predict(full_features)
        anomaly_dates = full_features.index[predictions == -1].tolist()
        print(f"Identified {len(anomaly_dates)} anomaly dates")
        
        # Monthly rebalancing dates
        monthly_dates = pd.date_range(start=full_returns.index[0], end=full_returns.index[-1], freq='M').tolist()
        all_potential_dates = sorted(list(set(monthly_dates + anomaly_dates)))
        rebalancing_dates = []
        last_date = None
        min_days_between = 30
        
        for date in all_potential_dates:
            if date not in full_returns.index:
                nearest_date = full_returns.index[full_returns.index.get_indexer([date], method='nearest')[0]]
                date = nearest_date
            if last_date is None or (date - last_date).days >= min_days_between:
                rebalancing_dates.append(date)
                last_date = date
        
        # Ensure latest date is included
        latest_date = full_returns.index[-1]
        if latest_date not in rebalancing_dates:
            rebalancing_dates.append(latest_date)
        rebalancing_dates = sorted(list(set(rebalancing_dates)))
        print(f"Total rebalancing dates: {len(rebalancing_dates)} from {min(rebalancing_dates)} to {max(rebalancing_dates)}")
        
        # Validation rebalancing dates
        val_rebalancing_dates = [d for d in rebalancing_dates if pd.to_datetime(self.val_start) <= d <= pd.to_datetime(self.val_end)]
        if not val_rebalancing_dates:
            print("Warning: No validation rebalancing dates. Using fallback.")
            val_rebalancing_dates = val_returns.index[::30].tolist()  # Fallback to every 30 days
        print(f"Validation rebalancing dates: {len(val_rebalancing_dates)}")
        
        state_dim = n_assets + 5  # Updated to include var_error
        print("Initialized state_dim: %d, n_assets: %d" % (state_dim, n_assets))
        agent = PPOAgent(state_dim, n_assets, max_stocks, min_stocks, max_weight, self.device).to(self.device)
        optimizer = optim.Adam(agent.parameters(), lr=3e-4)
        
        clip_param = 0.2
        value_loss_coef = 0.5
        entropy_coef = 0.05
        
        optimal_weights_dict = {}
        best_val_reward = float('-inf')
        best_weights = None
        best_tracking_weight = tracking_weight
        patience = 20
        patience_counter = 0
        tracking_weight_candidates = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
        final_weights = None
        
        for episode in tqdm(range(episodes), desc="PPO Training"):
            states, actions, old_log_probs, rewards, values = [], [], [], [], []
            
            with torch.no_grad():
                for rebal_date in rebalancing_dates:
                    try:
                        idx = full_returns.index.get_loc(rebal_date)
                        start_idx = max(0, idx - window_size)
                        
                        window_returns = full_returns_tensor[start_idx:idx]
                        window_benchmark = full_benchmark_tensor[start_idx:idx]
                        window_returns = torch.nan_to_num(window_returns, nan=0.0)
                        window_benchmark = torch.nan_to_num(window_benchmark, nan=0.0)
                        
                        if len(window_returns) < 1:
                            print("Skipping date %s: window_size %d < 1" % (rebal_date, len(window_returns)))
                            continue
                        
                        state_components = [torch.mean(window_returns, dim=0)]
                        market_indicators = torch.tensor([
                            window_benchmark.mean() if not torch.isnan(window_benchmark).all() else 0.0,
                            window_benchmark.std() if not torch.isnan(window_benchmark).all() else 0.0,
                            window_returns.mean() if not torch.isnan(window_benchmark).all() else 0.0,
                            window_returns.std().mean() if not torch.isnan(window_benchmark).all() else 0.0
                        ], device=self.device)
                        state_components.append(market_indicators)
                        
                        var_feature = torch.tensor(
                            [full_features.loc[rebal_date, 'var_error'] if 'var_error' in full_features.columns and rebal_date in full_features.index else 0.0],
                            device=self.device
                        )
                        state_components.append(var_feature)
                        
                        state = torch.cat(state_components)
                        if state.shape[0] != state_dim:
                            print("Invalid state dimension for %s: %s, expected: %d" % (rebal_date, state.shape, state_dim))
                            continue
                        
                        weights, log_prob = agent.get_action(state)
                        value = agent.forward(state)[2]
                        
                        # Store weights for all periods
                        optimal_weights_dict[rebal_date] = weights.cpu().numpy().copy()
                        
                        if rebal_date == full_returns.index[-1]:
                            final_weights = weights.cpu().numpy().copy()
                        
                        # Only collect training rewards for PPO updates
                        if rebal_date <= pd.to_datetime(self.train_end):
                            reward = self.objective_function(weights, window_returns, window_benchmark, tracking_weight)
                            if torch.isnan(reward) or torch.isinf(reward):
                                print("Invalid reward for %s: %s" % (rebal_date, reward))
                                continue
                            
                            states.append(state)
                            actions.append(weights)
                            old_log_probs.append(log_prob)
                            rewards.append(reward)
                            values.append(value)
                    except Exception as e:
                        print("Error processing date %s: %s" % (rebal_date, str(e)))
                        continue
            
            print(f"Episode {episode}: Stored {len(optimal_weights_dict)} weights, collected {len(states)} training states")
            if not states:
                print("Episode %d: No valid states collected." % episode)
                continue
            
            states = torch.stack(states)
            actions = torch.stack(actions)
            old_log_probs = torch.stack(old_log_probs)
            returns = torch.tensor(rewards, device=self.device)
            values = torch.cat(values)

            advantages = returns - values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            for _ in range(10):
                optimizer.zero_grad()
                mean, std, new_values = agent(states)
                dist = torch.distributions.Normal(mean, std)
                new_log_probs = dist.log_prob(actions)
                
                ratio = torch.exp(new_log_probs.sum(dim=-1) - old_log_probs.sum(dim=-1))
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1-clip_param, 1+clip_param) * advantages
                
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = nn.MSELoss()(new_values.squeeze(), returns)
                entropy = dist.entropy().mean()
                
                loss = actor_loss + value_loss_coef * critic_loss - entropy_coef * entropy
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()
            
            val_rewards_dict = {tw: [] for tw in tracking_weight_candidates}
            with torch.no_grad():
                for val_rebal_date in val_rebalancing_dates:
                    try:
                        idx = full_returns.index.get_loc(val_rebal_date)
                        start_idx = max(0, idx - window_size)
                        
                        window_returns = full_returns_tensor[start_idx:idx]
                        window_benchmark = full_benchmark_tensor[start_idx:idx]
                        window_returns = torch.nan_to_num(window_returns, nan=0.0)
                        window_benchmark = torch.nan_to_num(window_benchmark, nan=0.0)
                        
                        if len(window_returns) < 1:
                            print("Empty validation window for %s" % val_rebal_date)
                            continue
                        
                        state_components = [torch.mean(window_returns, dim=0)]
                        market_indicators = torch.tensor([
                            window_benchmark.mean() if not torch.isnan(window_benchmark).all() else 0.0,
                            window_benchmark.std() if not torch.isnan(window_benchmark).all() else 0.0,
                            window_returns.mean() if not torch.isnan(window_benchmark).all() else 0.0,
                            window_returns.std().mean() if not torch.isnan(window_benchmark).all() else 0.0
                        ], device=self.device)
                        state_components.append(market_indicators)
                        
                        var_feature = torch.tensor(
                            [full_features.loc[val_rebal_date, 'var_error'] if 'var_error' in full_features.columns and val_rebal_date in full_features.index else 0.0],
                            device=self.device
                        )
                        state_components.append(var_feature)
                        
                        state = torch.cat(state_components)
                        if state.shape[0] != state_dim:
                            print("Invalid validation state dimension for %s" % val_rebal_date)
                            continue
                        
                        weights, _ = agent.get_action(state)
                        for tw in tracking_weight_candidates:
                            reward = self.objective_function(weights, window_returns, window_benchmark, tw)
                            if not torch.isnan(reward):
                                val_rewards_dict[tw].append(reward)
                    except Exception as e:
                        print("Error processing validation date %s: %s" % (val_rebal_date, str(e)))
                        continue
            
            avg_val_rewards = {tw: torch.mean(torch.tensor(rewards, device=self.device)).item() if rewards else float('-inf') 
                               for tw, rewards in val_rewards_dict.items()}
            avg_train_reward = torch.mean(returns).item() if returns.numel() > 0 else float('-inf')
            
            best_tw = max(avg_val_rewards, key=avg_val_rewards.get)
            avg_val_reward = avg_val_rewards[best_tw]
            print("Episode %d: Training Mean Reward = %.4f, Validation Mean Reward = %.4f, Best Tracking Weight = %.2f" % 
                  (episode, avg_train_reward, avg_val_reward, best_tw))
            
            if avg_val_reward > best_val_reward:
                best_val_reward = avg_val_reward
                best_weights = optimal_weights_dict[max([d for d in optimal_weights_dict.keys() if d <= pd.to_datetime(self.train_end)])].copy()
                best_tracking_weight = best_tw
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("Early stopping at episode %d based on validation reward" % episode)
                    print("Best tracking weight at early stopping: %.2f" % best_tracking_weight)
                    break
            
            tracking_weight = best_tracking_weight
        
        self.rebalancing_dates = rebalancing_dates
        self.optimal_weights_dict = optimal_weights_dict

        if optimal_weights_dict and final_weights is not None:
            final_weights = final_weights.flatten()  # Ensure 1D array
            active_positions = (final_weights >= min_weight).sum()
            print("\nDRL Optimization completed successfully!")
            print("Number of rebalancing points: %d" % len(optimal_weights_dict))
            print("Number of active positions in final portfolio: %d" % active_positions)
            print("Final tracking weight selected: %.2f" % best_tracking_weight)
            
            min_allocation = 0.01
            zero_weight_indices = final_weights == 0
            
            if np.any(zero_weight_indices):
                print("\nFound %d stocks with 0%% allocation. Adjusting to minimum %.3f%%..." % 
                      (zero_weight_indices.sum(), min_allocation*100))
                total_min_allocation = zero_weight_indices.sum() * min_allocation
                non_zero_weights = final_weights[~zero_weight_indices]
                if non_zero_weights.sum() > 0:
                    reduction_factor = (1 - total_min_allocation) / non_zero_weights.sum()
                    final_weights[~zero_weight_indices] = non_zero_weights * reduction_factor
                else:
                    final_weights = np.ones_like(final_weights) * min_allocation
                final_weights[zero_weight_indices] = min_allocation
                final_weights = self.project_weights_numpy(final_weights, max_weight, min_stocks, min_weight)
            
            if active_positions < min_stocks:
                print("Warning: Final portfolio has fewer than %d stocks. Adjusting..." % min_stocks)
                inactive_indices = np.where(final_weights < min_weight)[0]
                if len(inactive_indices) > 0:
                    to_add = min_stocks - active_positions
                    if len(inactive_indices) < to_add:
                        print("Error: Not enough inactive stocks (%d) to meet min_stocks (%d)" % (len(inactive_indices), min_stocks))
                        raise ValueError("Cannot satisfy min_stocks=%d" % min_stocks)
                    np.random.shuffle(inactive_indices)
                    selected_indices = inactive_indices[:to_add]
                    final_weights[selected_indices] = min_weight
                    active_mask = final_weights >= min_weight
                    active_mask[selected_indices] = False
                    active_weights = final_weights[active_mask]
                    total_new_weight = to_add * min_weight
                    if active_weights.sum() > 0:
                        scale_factor = (1 - total_new_weight) / active_weights.sum()
                        final_weights[active_mask] = active_weights * scale_factor
                    else:
                        final_weights[active_mask] = (1 - total_new_weight) / active_mask.sum()
                    final_weights = self.project_weights_numpy(final_weights, max_weight, min_stocks, min_weight)
                    active_positions = (final_weights >= min_weight).sum()
            
            active_positions = (final_weights >= min_weight).sum()
            if active_positions > max_stocks:
                print("Warning: Final portfolio has more than %d stocks (%d). Trimming excess stocks..." % (max_stocks, active_positions))
                active_indices = np.where(final_weights >= min_weight)[0]
                sorted_active = sorted(active_indices, key=lambda i: final_weights[i], reverse=True)
                keep_indices = sorted_active[:max_stocks]
                trim_indices = sorted_active[max_stocks:]
                final_weights[trim_indices] = min_allocation
                final_weights = self.project_weights_numpy(final_weights, max_weight, min_stocks, min_weight)
            
            final_weights = self.project_weights_numpy(final_weights, max_weight, min_stocks, min_weight)
            
            assert np.all(final_weights <= max_weight + 1e-6), "Weights exceed max_weight: %s" % final_weights[final_weights > max_weight + 1e-6]
            assert abs(final_weights.sum() - 1) < 1e-6, "Weights do not sum to 1: %.6f" % final_weights.sum()
            assert (final_weights >= min_weight).sum() >= min_stocks, "Fewer than %d stocks: %d" % (min_stocks, (final_weights >= min_weight).sum())
            assert (final_weights >= min_weight).sum() <= max_stocks, "More than %d stocks: %d" % (max_stocks, (final_weights >= min_weight).sum())
            
            test_returns = self.returns.loc[self.test_start:]
            test_benchmark = self.benchmark_returns.loc[self.test_start:]
            if not test_returns.empty:
                final_weights_tensor = self.to_tensor(final_weights)
                test_portfolio_returns = torch.sum(self.to_tensor(test_returns) * final_weights_tensor, dim=1)
                test_benchmark_returns = self.to_tensor(test_benchmark)
                print("\nOut-of-Sample Testing Results (2024 onwards):")
                print("Mean Daily Portfolio Return: %.4f" % test_portfolio_returns.mean().item())
                print("Mean Daily Benchmark Return: %.4f" % test_benchmark_returns.mean().item())
                print("Annualized Portfolio Volatility: %.2f%%" % (test_portfolio_returns.std().item() * np.sqrt(252) * 100))
                print("Annualized Benchmark Volatility: %.2f%%" % (test_benchmark_returns.std().item() * np.sqrt(252) * 100))
            
            return final_weights
        
        print("No optimal weights found. Falling back to equal weights for min_stocks.")
        final_weights = np.ones(n_assets) * min_weight
        active_indices = np.random.choice(n_assets, min_stocks, replace=False)
        final_weights[active_indices] = min_weight
        final_weights = self.project_weights_numpy(final_weights, max_weight, min_stocks, min_weight)
        return final_weights

    def compute_performance_metrics(self, portfolio_returns, benchmark_returns, period_name, start_date, end_date, rf_rate=0.0429):
        """Compute portfolio performance metrics with properly corrected CVaR calculation."""
        if len(portfolio_returns) == 0 or len(benchmark_returns) == 0:
            print("\nNo data for %s (%s-%s)" % (period_name, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')))
            return None
        
        ann_return = portfolio_returns.mean() * 252
        benchmark_ann_return = benchmark_returns.mean() * 252
        ann_vol = portfolio_returns.std() * np.sqrt(252)
        benchmark_ann_vol = benchmark_returns.std() * np.sqrt(252)
        excess_return = ann_return - benchmark_ann_return
        
        sharpe = (ann_return - rf_rate) / ann_vol if ann_vol != 0 else 0
        benchmark_sharpe = (benchmark_ann_return - rf_rate) / benchmark_ann_vol if benchmark_ann_vol != 0 else 0
        
        downside_returns = portfolio_returns[portfolio_returns < 0]
        benchmark_downside = benchmark_returns[benchmark_returns < 0]
        downside_vol = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else np.inf
        benchmark_downside_vol = benchmark_downside.std() * np.sqrt(252) if len(benchmark_downside) > 0 else np.inf
        sortino = (ann_return - rf_rate) / downside_vol if downside_vol != np.inf else 0
        benchmark_sortino = (benchmark_ann_return - rf_rate) / benchmark_downside_vol if benchmark_downside_vol != np.inf else 0
        
        cum_rets = (1 + portfolio_returns).cumprod()
        cum_bench = (1 + benchmark_returns).cumprod()
        rolling_max = cum_rets.expanding(min_periods=1).max()
        drawdowns = (cum_rets - rolling_max) / rolling_max
        max_drawdown = drawdowns.min()
        rolling_max_bench = cum_bench.expanding(min_periods=1).max()
        drawdowns_bench = (cum_bench - rolling_max_bench) / rolling_max_bench
        max_drawdown_bench = drawdowns_bench.min()
        
        calmar = ann_return / abs(max_drawdown) if max_drawdown != 0 else float('inf')
        benchmark_calmar = benchmark_ann_return / abs(max_drawdown_bench) if max_drawdown_bench != 0 else float('inf')
        
        covar = np.cov(portfolio_returns, benchmark_returns)[0,1]
        benchmark_var = np.var(benchmark_returns)
        beta = covar / benchmark_var if benchmark_var != 0 else 1
        tracking_error = np.std(portfolio_returns - benchmark_returns) * np.sqrt(252)
        
        # Properly corrected CVaR and VaR calculations
        portfolio_var_95 = calculate_var_proper(portfolio_returns, confidence_level=0.95)
        benchmark_var_95 = calculate_var_proper(benchmark_returns, confidence_level=0.95)
        portfolio_var_99 = calculate_var_proper(portfolio_returns, confidence_level=0.99)
        benchmark_var_99 = calculate_var_proper(benchmark_returns, confidence_level=0.99)
        
        portfolio_cvar_95 = calculate_cvar_proper(portfolio_returns, confidence_level=0.95)
        benchmark_cvar_95 = calculate_cvar_proper(benchmark_returns, confidence_level=0.95)
        portfolio_cvar_99 = calculate_cvar_proper(portfolio_returns, confidence_level=0.99)
        benchmark_cvar_99 = calculate_cvar_proper(benchmark_returns, confidence_level=0.99)
        
        print("\nPeriod: %s (%s to %s)" % (period_name, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')))
        print("=" * 60)
        print("%-25s %12s %12s" % ("", "Portfolio", "QQQ"))
        print("%-25s %11.2f%% %11.2f%%" % ("Annual Return", ann_return*100, benchmark_ann_return*100))
        print("%-25s %11.2f%% %12s" % ("Excess Return", excess_return*100, "N/A"))
        print("%-25s %11.2f%% %12s" % ("Tracking Error", tracking_error*100, "N/A"))
        print("%-25s %11.2f%% %11.2f%%" % ("Annual Volatility", ann_vol*100, benchmark_ann_vol*100))
        print("%-25s %12.2f %12.2f" % ("Sharpe Ratio", sharpe, benchmark_sharpe))
        print("%-25s %12.2f %12.2f" % ("Sortino Ratio", sortino, benchmark_sortino))
        #print("%-25s %12.2f %12.2f" % ("Calmar Ratio", calmar, benchmark_calmar))
        print("%-25s %11.2f%% %11.2f%%" % ("Maximum Drawdown", max_drawdown*100, max_drawdown_bench*100))
        print("%-25s %12.2f %12.2f" % ("Beta", beta, 1.00))
        print("%-25s %11.2f%% %11.2f%%" % ("95% Daily VaR", portfolio_var_95*100, benchmark_var_95*100))
        print("%-25s %11.2f%% %11.2f%%" % ("99% Daily VaR", portfolio_var_99*100, benchmark_var_99*100))
        print("%-25s %11.2f%% %11.2f%%" % ("95% Daily CVaR", portfolio_cvar_95*100, benchmark_cvar_95*100))
        print("%-25s %11.2f%% %11.2f%%" % ("99% Daily CVaR", portfolio_cvar_99*100, benchmark_cvar_99*100))
        
        
    
        return {
            'ann_return': ann_return, 'ann_vol': ann_vol, 'sharpe': sharpe, 'sortino': sortino,
            'calmar': calmar, 'max_drawdown': max_drawdown, 'beta': beta,
            'tracking_error': tracking_error, 
            'var_95_daily': portfolio_var_95, 'var_99_daily': portfolio_var_99,
            'cvar_95_daily': portfolio_cvar_95, 'cvar_99_daily': portfolio_cvar_99
        }

    def plot_results(self, weights, output_file_pie='QQQ_portfolio_allocation.png', output_file_returns='QQQ_cumulative_returns.png'):
        """Plot portfolio allocation and cumulative returns in two separate plots, with HSI-style formatting."""
        if self.returns is None or self.benchmark_returns is None:
            print("Error: No returns data available for plotting.")
            return
        
        weights = weights.cpu().numpy() if torch.is_tensor(weights) else weights
        self.final_weights = weights.copy()
        
        # Dividend map with payment frequencies and amounts
        DIVIDEND_INFO = {
            'QQQ': {'amount': 0.7157, 'frequency': 4, 'total_annual': 2.8628},     # Quarterly
            'YQQQ': {'amount': 0.265, 'frequency': 12, 'total_annual': 3.18},      # Monthly  
            'QYLD': {'amount': 0.165, 'frequency': 12, 'total_annual': 1.98},      # Monthly
            'TQQQ': {'amount': 0.19773, 'frequency': 4, 'total_annual': 0.79092}   # Quarterly
        }
        
        portfolio_returns = pd.Series(index=self.returns.index, dtype=float)
        
        # Apply weights at rebalancing dates
        for i, date in enumerate(self.rebalancing_dates):
            if date not in self.returns.index:
                nearest_date = self.returns.index[self.returns.index.get_indexer([date], method='nearest')[0]]
                print(f"Adjusting rebalancing date {date} to nearest {nearest_date}")
                date = nearest_date
            start_idx = self.returns.index.get_loc(date)
            if i + 1 < len(self.rebalancing_dates):
                next_date = self.rebalancing_dates[i + 1]
                if next_date not in self.returns.index:
                    nearest_next = self.returns.index[self.returns.index.get_indexer([next_date], method='nearest')[0]]
                    print(f"Adjusting next rebalancing date {next_date} to nearest {nearest_next}")
                    next_date = nearest_next
                end_idx = self.returns.index.get_loc(next_date)
            else:
                end_idx = len(self.returns)
            period_weights = self.optimal_weights_dict.get(date, weights)
            portfolio_returns.iloc[start_idx:end_idx] = (self.returns.iloc[start_idx:end_idx] * period_weights).sum(axis=1)
        
        # Handle NaNs
        if portfolio_returns.isna().any():
            print(f"Interpolating {portfolio_returns.isna().sum()} NaN returns")
            portfolio_returns = portfolio_returns.interpolate(method='linear').fillna(method='ffill').fillna(method='bfill')
        
        # Create dividend-adjusted returns with proper timing
        def get_dividend_dates(start_date, end_date, frequency):
            """Generate dividend payment dates based on frequency."""
            dates = []
            current = pd.to_datetime(start_date)
            end = pd.to_datetime(end_date)
            
            if frequency == 4:  # Quarterly: March, June, September, December
                months = [3, 6, 9, 12]
            elif frequency == 12:  # Monthly: every month
                months = list(range(1, 13))
            else:
                return dates
            
            year = current.year
            while current <= end:
                for month in months:
                    if year < current.year:
                        break
                    div_date = pd.to_datetime(f'{year}-{month:02d}-01') + pd.offsets.MonthEnd(0)
                    if current <= div_date <= end:
                        nearest_trading_day = self.returns.index[self.returns.index.get_indexer([div_date], method='nearest')[0]]
                        if abs((nearest_trading_day - div_date).days) <= 5:
                            dates.append(nearest_trading_day)
                year += 1
                current = pd.to_datetime(f'{year}-01-01')
            
            return sorted(list(set(dates)))
        
        # Calculate dividend-adjusted returns
        portfolio_returns_adj = portfolio_returns.copy()
        benchmark_returns_adj = self.benchmark_returns.copy()
        
        start_date = self.returns.index[0]
        end_date = self.returns.index[-1]
        
        print("Applying dividends on actual payment dates...")
        
        # Apply portfolio dividends
        for asset in self.returns.columns:
            if asset in DIVIDEND_INFO:
                div_info = DIVIDEND_INFO[asset]
                div_dates = get_dividend_dates(start_date, end_date, div_info['frequency'])
                
                print(f"{asset}: {len(div_dates)} dividend payments over period")
                
                for div_date in div_dates:
                    if div_date in self.df.index:
                        price_at_div = self.df.loc[div_date, asset]
                        if price_at_div > 0:
                            div_yield = div_info['amount'] / price_at_div
                            portfolio_weight = weights[self.returns.columns.get_loc(asset)]
                            portfolio_returns_adj.loc[div_date] += portfolio_weight * div_yield
        
        # Apply QQQ benchmark dividends
        qqq_div_dates = get_dividend_dates(start_date, end_date, 4)
        print(f"QQQ: {len(qqq_div_dates)} dividend payments over period")
        
        for div_date in qqq_div_dates:
            if div_date in self.df.index:
                price_at_div = self.df.loc[div_date, 'QQQ']
                if price_at_div > 0:
                    div_yield = DIVIDEND_INFO['QQQ']['amount'] / price_at_div
                    benchmark_returns_adj.loc[div_date] += div_yield
        
        # Compute cumulative returns
        cum_returns_adj = (1 + portfolio_returns_adj).cumprod()
        cum_benchmark_adj = (1 + benchmark_returns_adj).cumprod()
        cum_returns_price = (1 + portfolio_returns).cumprod()
        cum_benchmark_price = (1 + self.benchmark_returns).cumprod()
        
        if portfolio_returns_adj.empty or cum_benchmark_adj.empty:
            print("Error: Empty returns data. Cannot generate plots.")
            return
        
        # Pie chart for portfolio allocation
        fig_pie = plt.figure(figsize=(10, 10))
        min_weight = 0.01
        mask = weights >= min_weight
        filtered_weights = weights[mask]
        filtered_labels = [self.returns.columns[i] for i in range(len(self.returns.columns)) if mask[i]]
        
        # Gold-based color palette
        gold_colors = [
            'tan', 'papayawhip', 'burlywood', 'antiquewhite', 'bisque',
            'wheat', 'darkgoldenrod', 'goldenrod', 'gold',
            'khaki', 'palegoldenrod', 'darkkhaki'
        ]
        
        n_assets = len(filtered_weights)
        if n_assets <= len(gold_colors):
            colors_to_use = gold_colors[:n_assets]
        else:
            from matplotlib.colors import LinearSegmentedColormap
            aqua_cmap = LinearSegmentedColormap.from_list(
                'gold_gradient',
                ['tan', 'goldenrod', 'gold', 'darkkhaki'],
                N=n_assets
            )
            colors_to_use = [aqua_cmap(i/n_assets) for i in range(n_assets)]
        
        # Sort by weight
        weight_order = sorted(range(len(filtered_weights)), key=lambda i: filtered_weights[i], reverse=True)
        sorted_weights = [filtered_weights[i] for i in weight_order]
        sorted_labels = [filtered_labels[i] for i in weight_order]
        
        plt.pie(sorted_weights, 
                labels=sorted_labels, 
                autopct='%1.1f%%', 
                startangle=90,
                colors=colors_to_use,
                textprops={'fontsize': 14}, 
                labeldistance=1.1,
                wedgeprops=dict(width=0.8, edgecolor='white', linewidth=1),
                pctdistance=0.85)
        
        plt.title('Portfolio Allocation', pad=20, fontsize=24)
        plt.tight_layout()
        plt.savefig(output_file_pie, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
        
        if os.path.exists(output_file_pie):
            print(f"\nPie chart successfully saved to '{output_file_pie}'")
        else:
            print(f"\nError: Pie chart file '{output_file_pie}' was not saved successfully")
        
        plt.close(fig_pie)

        # Cumulative returns plot
        fig_returns = plt.figure(figsize=(12, 6))
        plt.plot(cum_returns_adj.index, (cum_returns_adj - 1) * 100, 
                label='Portfolio (with dividends)', linewidth=2, color='tan')
        plt.plot(cum_benchmark_adj.index, (cum_benchmark_adj - 1) * 100, 
                label='QQQ (with dividends)', linewidth=2, color='lightcoral')
        plt.plot(cum_returns_price.index, (cum_returns_price - 1) * 100, 
                label='Portfolio', linewidth=1, color='lightblue', alpha=0.7)
        plt.plot(cum_benchmark_price.index, (cum_benchmark_price - 1) * 100, 
                label='QQQ', linewidth=1, color='moccasin', alpha=0.7)
        
        plt.axvline(pd.to_datetime(self.val_start), color='gray', linestyle='--', linewidth=1)
        plt.axvline(pd.to_datetime(self.test_start), color='gray', linestyle='--', linewidth=1)
        
        for date in self.rebalancing_dates:
            plt.axvline(date, color='red', linestyle=':', alpha=0.3)
        plt.plot([], [], color='red', linestyle=':', label='Rebalancing Points', alpha=0.3)
        
        plt.xlabel('Date', fontsize=18)
        plt.ylabel('Cumulative Return (%)', fontsize=18)
        plt.legend(fontsize=12, loc='upper left')
        plt.grid(True)
        plt.xticks(rotation=45, fontsize=12)
        plt.yticks(fontsize=12)
        
        plt.tight_layout()
        plt.savefig(output_file_returns, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
        
        if os.path.exists(output_file_returns):
            print(f"\nCumulative returns plot successfully saved to '{output_file_returns}'")
        else:
            print(f"\nError: Cumulative returns plot file '{output_file_returns}' was not saved successfully")
        
        plt.close(fig_returns)

        # Performance metrics
        print("\nPerformance Analysis (Dividend-Adjusted)")
        print("=" * 50)
        
        periods = [
            #('Full Period', self.returns.index[0], self.returns.index[-1]),
            ('Training', pd.to_datetime(self.train_start), pd.to_datetime(self.val_start)),
            ('Validation', pd.to_datetime(self.val_start), pd.to_datetime(self.test_start)),
            ('Testing', pd.to_datetime(self.test_start), self.returns.index[-1])
        ]
        
        for period_name, start_date, end_date in periods:
            mask = (self.returns.index >= start_date) & (self.returns.index <= end_date)
            period_prices = self.df.loc[start_date:end_date]
            period_returns = self.returns.loc[start_date:end_date]
            period_benchmark = self.benchmark_returns.loc[start_date:end_date]
            period_portfolio_returns = portfolio_returns.loc[start_date:end_date]
            
            if period_returns.empty or period_benchmark.empty or period_prices.empty:
                print(f"\nNo data for {period_name} ({start_date.strftime('%Y-%m-%d')}-{end_date.strftime('%Y-%m-%d')})")
                continue
            
            start_prices = period_prices.iloc[0]
            dividend_yields = pd.Series(0.0, index=period_returns.columns)
            for asset in period_returns.columns:
                if asset in DIVIDEND_INFO and asset in start_prices:
                    dividend_yields[asset] = DIVIDEND_INFO[asset]['total_annual'] / start_prices[asset] if start_prices[asset] != 0 else 0.0
            
            benchmark_yield = DIVIDEND_INFO['QQQ']['total_annual'] / start_prices['QQQ'] if start_prices['QQQ'] != 0 else 0.0
            
            daily_div_yield = dividend_yields / 252
            period_returns_adj = period_returns + daily_div_yield
            portfolio_returns_adj_period = period_portfolio_returns + (daily_div_yield * weights).sum()
            benchmark_returns_adj_period = period_benchmark + benchmark_yield / 252
            
            self.compute_performance_metrics(portfolio_returns_adj_period, benchmark_returns_adj_period, 
                                        period_name, start_date, end_date)
        
        print("\n" + "="*50)
        print("Final Portfolio Weights")
        print("="*50)
        weights_df = pd.DataFrame({
            'Asset': self.returns.columns,
            'Weight': ["%.2f%%" % (w*100) for w in weights]
        })
        weights_df = weights_df.sort_values('Weight', ascending=False)
        print(weights_df.to_string(index=False))
        
        # Dividend impact summary
        final_portfolio_adj = (cum_returns_adj.iloc[-1] - 1) * 100
        final_portfolio_price = (cum_returns_price.iloc[-1] - 1) * 100
        final_benchmark_adj = (cum_benchmark_adj.iloc[-1] - 1) * 100
        final_benchmark_price = (cum_benchmark_price.iloc[-1] - 1) * 100
        
        print(f"\nDividend Impact Summary:")
        print(f"Portfolio: {final_portfolio_price:.1f}% (price) vs {final_portfolio_adj:.1f}% (with dividends)")
        print(f"Benchmark: {final_benchmark_price:.1f}% (price) vs {final_benchmark_adj:.1f}% (with dividends)")
        print(f"Portfolio dividend boost: {final_portfolio_adj - final_portfolio_price:.1f}%")
        print(f"Benchmark dividend boost: {final_benchmark_adj - final_benchmark_price:.1f}%")

    def load_data(self):
        """Load and preprocess price data from Excel file, compute log returns."""
        try:
            if not os.path.exists(self.file_path):
                raise FileNotFoundError("File %s not found" % self.file_path)
            self.df = pd.read_excel(self.file_path, index_col='Date', parse_dates=True)
            print("Raw column names before cleaning: %s" % list(self.df.columns))
            print("Column types: %s" % [type(col) for col in self.df.columns])
            
            new_columns = []
            nan_count = 0
            for i, col in enumerate(self.df.columns):
                if pd.isna(col):
                    new_columns.append('ASSET_%d' % nan_count)
                    nan_count += 1
                    print("Replacing NaN column at index %d with ASSET_%d" % (i, nan_count))
                else:
                    cleaned_col = str(col).strip().replace("'", "").replace('"', '').replace('\ufeff', '')
                    if not cleaned_col:
                        new_columns.append('ASSET_%d' % nan_count)
                        nan_count += 1
                        print("Replacing empty column at index %d with ASSET_%d" % (i, nan_count))
                    else:
                        new_columns.append(cleaned_col)
            
            self.df.columns = new_columns
            print("Columns after cleaning: %s" % list(self.df.columns))
            
            if 'QQQ' not in self.df.columns:
                for col in self.df.columns:
                    if str(col).strip() == 'QQQ':
                        print("Found 'QQQ' as %s. Renaming to 'QQQ'" % col)
                        self.df.rename(columns={col: 'QQQ'}, inplace=True)
                        break
                if 'QQQ' not in self.df.columns:
                    raise ValueError("Benchmark 'QQQ' not found in data")
            
            print("Date range: %s to %s" % (self.df.index.min(), self.df.index.max()))
            if self.df.empty or not pd.api.types.is_datetime64_any_dtype(self.df.index):
                raise ValueError("Invalid or empty data")
            
            nan_percentage = self.df.isna().sum().sum() / self.df.size * 100
            print("Percentage of NaNs in prices: %.2f%%" % nan_percentage)
            if nan_percentage > 10:
                print("Warning: High NaN percentage in prices (%.2f%%)" % nan_percentage)
            if self.df.isna().any().any():
                print("Warning: Filling NaNs with forward/backward fill")
                self.df = self.df.fillna(method='ffill').fillna(method='bfill')
            
            zero_percentage = (self.df == 0).sum().sum() / self.df.size * 100
            print("Percentage of zero prices: %.2f%%" % zero_percentage)
            if zero_percentage > 50:
                print("Warning: High zero percentage in prices (%.2f%%)" % zero_percentage)
            
            if len(self.df) < 252:
                print("Warning: Data has fewer than 252 trading days: %d" % len(self.df))
            
            log_returns = np.log(self.df / self.df.shift(1)).dropna()
            log_returns = log_returns.fillna(0)
            self.benchmark_returns = log_returns['QQQ']
            self.returns = log_returns.drop('QQQ', axis=1)
            
            corr_matrix = self.returns.corr()
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = [column for column in upper.columns if any(upper[column] > 0.98)]
            if to_drop:
                print(f"Removing highly correlated assets: {to_drop}")
                self.returns = self.returns.drop(columns=to_drop)
                self.df = self.df.drop(columns=to_drop)
            
            if 'SQQQ' in self.returns.columns:
                self.returns['SQQQ'] = self.returns['SQQQ'].clip(-1, 1)
                print("Clipped SQQQ returns to [-1, 1]")
            
            print("Data loaded successfully. Returns shape: %s" % str(self.returns.shape))
            print("Number of assets: %d" % len(self.returns.columns))
            print("NaNs in returns: %d" % self.returns.isna().sum().sum())
            print("Zero returns: %d" % (self.returns == 0).sum().sum())
            return True
        except Exception as e:
            print("Error loading data: %s" % str(e))
            return False

    def export_rebalancing_allocations(self, weights):
        """Export rebalancing allocations to CSV."""
        try:
            if hasattr(self, 'optimal_weights_dict') and self.optimal_weights_dict:
                self.final_weights = weights.flatten()
                allocations = pd.DataFrame(self.optimal_weights_dict).T
                allocations.columns = self.returns.columns
                allocations.index.name = 'Date'
                allocations = allocations.sort_index()
                latest_date = self.returns.index[-1]
                allocations.loc[latest_date] = self.final_weights
                train_weights = allocations[allocations.index <= pd.to_datetime(self.train_end)]
                val_weights = allocations[(allocations.index >= pd.to_datetime(self.val_start)) & (allocations.index <= pd.to_datetime(self.val_end))]
                test_weights = allocations[allocations.index >= pd.to_datetime(self.test_start)]
                print(f"Exporting: Training weights ({len(train_weights)}), Validation weights ({len(val_weights)}), Testing weights ({len(test_weights)})")
                allocations.to_csv('QQQ_FC_DRL.csv')
                print("\nAllocations exported to 'QQQ_FC_DRL.csv'")
                print(f"Included weights for {len(allocations)} rebalancing dates from {allocations.index.min()} to {allocations.index.max()}")
                return allocations
            else:
                print("\nNo rebalancing allocations available. Exporting final weights only.")
                allocations = pd.DataFrame([weights.flatten()], index=[self.returns.index[-1]], columns=self.returns.columns)
                allocations.index.name = 'Date'
                allocations.to_csv('QQQ_FC_DRL.csv')
                print("\nFinal weights exported to 'QQQ_FC_DRL.csv'")
                return allocations
        except Exception as e:
            print("Error exporting allocations: %s" % str(e))
            return None

def main():
    set_all_seeds(1126)
    file_path = 'F:/US Research/QQQ Party.xlsx'
    try:
        optimizer = PortfolioOptimizer(file_path)
        optimal_weights = optimizer.optimize_portfolio_with_drl(episodes=500)
        if optimal_weights is None:
            print("Optimization failed.")
            return
        optimizer.plot_results(
            optimal_weights,
            output_file_pie='QQQ_portfolio_allocation.png',
            output_file_returns='QQQ_cumulative_returns.png'
        )
        allocations_df = optimizer.export_rebalancing_allocations(optimal_weights)
        if allocations_df is not None:
            print("\nSample of exported allocations:")
            print(allocations_df.head())
    except Exception as e:
        print("Error in main execution: %s" % str(e))

if __name__ == "__main__":
    main()