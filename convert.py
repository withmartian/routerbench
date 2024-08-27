import pandas as pd
import argparse

def convert_pkl_to_csv(pkl_file, csv_file):
    # Load the pickle file
    data = pd.read_pickle(pkl_file)
    print(data)
    
    # Save the DataFrame to a CSV file
    data.to_csv(csv_file, index=False)
    print(f"Data successfully saved to {csv_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Convert a pickle file to a CSV file')
    parser.add_argument('--pkl_file', type=str, required=True, help='Path to the input pickle file')
    args = parser.parse_args()
    
    convert_pkl_to_csv(args.pkl_file, 'routerbench_raw.csv')
