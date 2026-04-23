import pandas as pd
import numpy as np

def create_test_yield_csv(filename='test_yield_data.csv', n_rows=10, random_seed=42):
    """
    Generate a test CSV for crop yield prediction.
    
    Parameters:
    - filename: output CSV file name
    - n_rows: number of test rows to generate
    - random_seed: for reproducibility (if using random sampling)
    """
    # Fixed example data (can be extended or randomized)
    data = {
        'Region': ['North', 'South', 'East', 'West', 'North', 'South', 'East', 'West', 'North', 'South'],
        'Soil_Type': ['Loam', 'Clay', 'Sandy', 'Loam', 'Silt', 'Peaty', 'Chalky', 'Clay', 'Sandy', 'Loam'],
        'Crop': ['Wheat', 'Rice', 'Maize', 'Barley', 'Soybean', 'Cotton', 'Wheat', 'Rice', 'Maize', 'Barley'],
        'Rainfall_mm': [450, 600, 350, 500, 550, 800, 300, 700, 400, 480],
        'Temperature_Celsius': [25, 28, 22, 26, 24, 30, 20, 27, 23, 25],
        'Fertilizer_Used': [1, 1, 0, 1, 1, 1, 0, 1, 1, 1],
        'Irrigation_Used': [1, 1, 1, 0, 1, 1, 0, 1, 0, 1],
        'Weather_Condition': ['Sunny', 'Rainy', 'Cloudy', 'Sunny', 'Sunny', 'Rainy', 'Cloudy', 'Sunny', 'Rainy', 'Cloudy'],
        'Days_to_Harvest': [120, 150, 100, 130, 140, 180, 110, 160, 115, 125]
    }
    
    # If more rows are needed, we can sample with replacement or generate randomly
    if n_rows > 10:
        np.random.seed(random_seed)
        indices = np.random.choice(10, n_rows, replace=True)
        df = pd.DataFrame({k: [v[i] for i in indices] for k, v in data.items()})
    else:
        df = pd.DataFrame(data).head(n_rows)
    
    # Add slight variations to numerical columns for more realistic testing
    if n_rows > 10:
        df['Rainfall_mm'] += np.random.randint(-20, 21, size=n_rows)
        df['Temperature_Celsius'] += np.random.uniform(-1, 1, size=n_rows).round(1)
        df['Days_to_Harvest'] += np.random.randint(-5, 6, size=n_rows)
    
    df.to_csv(filename, index=False)
    print(f"✅ Test CSV saved as '{filename}' with {len(df)} rows.")
    return df

if __name__ == "__main__":
    # Generate default test file with 10 rows
    create_test_yield_csv('test_yield_data.csv', n_rows=10)
    
    # To generate a larger random test set, uncomment the next line
    # create_test_yield_csv('test_yield_large.csv', n_rows=50)