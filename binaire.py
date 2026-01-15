import numpy as np

def step(x):
    return 1 if x >= 0 else 0

# Détection intervalles
def interval_165_195(T):
    return step(T - 165) * step(195 - T)

def interval_155_185(T):
    return step(T - 155) * step(185 - T)

# Réseau final
def S1(G, T):
    N1 = interval_165_195(T)
    N2 = interval_155_185(T)
    return step(N1*(1-G) + N2*G - 0.5)

# Testsimport numpy as np

# Core activation function
def activate_threshold(val, threshold=0):
    """Returns 1 if value meets or exceeds the threshold, else 0."""
    return int(val >= threshold)

def check_range(value, lower, upper):
    """Utility to determine if a value falls within a specific inclusive range."""
    return activate_threshold(value - lower) * activate_threshold(upper - value)

def classifier_model(gender_bit, temperature):
    """
    Main logic for signal processing based on gender and temperature inputs.
    gender_bit: 0 for Male, 1 for Female
    """
    # Define bounds for the two specific detection windows
    win_a = check_range(temperature, 165, 195)
    win_b = check_range(temperature, 155, 185)
    
    # Calculate weighted sum based on the gender toggle
    # Logic: (Window A if Male) OR (Window B if Female)
    weighted_sum = (win_a * (1 - gender_bit)) + (win_b * gender_bit)
    
    return activate_threshold(weighted_sum, 0.5)

# --- Execution & Verification ---
if __name__ == "__main__":
    test_cases = [
        ("Homme 170", 0, 170),
        ("Femme 160", 1, 160),
        ("Femme 200", 1, 200)
    ]

    for label, g, t in test_cases:
        result = classifier_model(g, t)
        print(f"{label} → {result}")
print("Homme 170 →", S1(0,170))
print("Femme 160 →", S1(1,160))
print("Femme 200 →", S1(1,200))
