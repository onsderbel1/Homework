import numpy as np
import matplotlib.pyplot as plt

# --- Data Generation Logic ---

def gaussian_target(gender, temp):
    """Calculates target value based on gender-specific Gaussian distributions."""
    # Gender-specific parameters: (center, spread)
    params = {0: (180, 10), 1: (170, 10)} 
    mu, sigma = params.get(gender)
    
    exponent = -((temp - mu) / sigma) ** 2
    return np.exp(exponent)

# Dataset synthesis
features, labels = [], []
for g in [0, 1]:
    for t in range(10, 211):
        features.append([g, t])
        labels.append(gaussian_target(g, t))

inputs = np.array(features, dtype=float)
targets = np.array(labels, dtype=float).reshape(-1, 1)

# Feature Scaling (Standardization)
t_mean, t_std = inputs[:, 1].mean(), inputs[:, 1].std()
inputs_scaled = inputs.copy()
inputs_scaled[:, 1] = (inputs[:, 1] - t_mean) / t_std

# --- Math Utilities ---

def logit(z): 
    return 1 / (1 + np.exp(-z))

def logit_derivative(z): 
    s = logit(z)
    return s * (1 - s)

# --- Network Engine ---

def optimize_network(X, Y, learning_rate=0.05, iterations=2000):
    # Parameter Initialization (Xavier-like light randomization)
    model = {
        'w_h': np.random.randn(2, 2) * 0.1,
        'b_h': np.zeros((1, 2)),
        'w_o': np.random.randn(2, 1) * 0.1,
        'b_o': np.zeros((1, 1))
    }
    
    history = []

    for i in range(iterations):
        # 1. Propagation (Forward)
        net_h = X @ model['w_h'] + model['b_h']
        act_h = logit(net_h)
        
        net_o = act_h @ model['w_o'] + model['b_o']
        predictions = logit(net_o)

        # 2. Compute Error (MSE)
        error = predictions - Y
        mse = np.mean(error**2)
        history.append(mse)

        # 3. Backpropagation (Gradient Descent)
        grad_o = error * logit_derivative(net_o)
        dw_o = act_h.T @ grad_o
        db_o = np.sum(grad_o, axis=0)

        grad_h = (grad_o @ model['w_o'].T) * logit_derivative(net_h)
        dw_h = X.T @ grad_h
        db_h = np.sum(grad_h, axis=0)

        # 4. Weight Updates
        model['w_o'] -= learning_rate * dw_o
        model['b_o'] -= learning_rate * db_o
        model['w_h'] -= learning_rate * dw_h
        model['b_h'] -= learning_rate * db_h

    return model, history

# --- Execution ---

trained_model, loss_log = optimize_network(inputs_scaled, targets)

plt.figure(figsize=(8, 4))
plt.plot(loss_log, color='royalblue', linewidth=2)
plt.xlabel("Iteration")
plt.ylabel("Mean Squared Error")
plt.title("Convergence Profile")
plt.grid(True, alpha=0.3)
plt.show()

def run_inference(gender, temp):
    # Scale input using training statistics
    temp_norm = (temp - t_mean) / t_std
    sample = np.array([[gender, temp_norm]])
    
    # Forward pass
    h = logit(sample @ trained_model['w_h'] + trained_model['b_h'])
    return logit(h @ trained_model['w_o'] + trained_model['b_o'])[0, 0]

print(f"Prediction (Male 165): {run_inference(0, 165):.4f}")
print(f"Prediction (Female 185): {run_inference(1, 185):.4f}")