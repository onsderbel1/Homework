import numpy as np

# Neural Activation Utilities
def relu_activation(x):
    return np.maximum(0, x)

def compute_softmax(logits):
    exponents = np.exp(logits)
    return exponents / np.sum(exponents)

# ---------------------------------------------------------
# S2 Label Classification Engine
# ---------------------------------------------------------

def evaluate_s2_status(temp, color_key):
    """
    Classifies status into Categorical One-Hot Arrays:
    [1,0,0] -> HIGH
    [0,1,0] -> MEDIUM
    [0,0,1] -> LOW
    """
    # Grouping categories by intensity profiles
    darker_shades = {"noir", "châtain", "blond"}
    lighter_shades = {"gris", "blanc", "autre"}

    # Define categorical outputs
    HIGH_SIGNAL   = np.array([1, 0, 0])
    MEDIUM_SIGNAL = np.array([0, 1, 0])
    LOW_SIGNAL    = np.array([0, 0, 1])

    # Logic Path 1: High Intensity Range
    if 160 <= temp <= 190 and color_key in darker_shades:
        return HIGH_SIGNAL

    # Logic Path 2: Extreme Temperature Outliers
    if (temp < 150 or temp > 200) and color_key in lighter_shades:
        return LOW_SIGNAL

    # Logic Path 3: Default baseline
    return MEDIUM_SIGNAL

# --- Test Suite ---
if __name__ == "__main__":
    samples = [
        (201, "gris", "Homme 201 gris"),
        (185, "blond", "Femme 185 blond"),
        (159, "noir", "159 noir")
    ]

    for t, c, label in samples:
        prediction = evaluate_s2_status(t, c)
        print(f"{label} → {prediction}")