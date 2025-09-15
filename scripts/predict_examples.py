"""Interactive script to test all API endpoints with sample data."""

import json
import pandas as pd
import requests
from typing import Dict, Any


API_BASE_URL = "http://localhost:8000"


def load_sample_data() -> pd.DataFrame:
    """Load sample data from future_unseen_examples.csv."""
    try:
        return pd.read_csv("data/future_unseen_examples.csv", dtype={"zipcode": str})
    except FileNotFoundError:
        print("Warning: Sample data file not found. Using fallback data.")
        # Fallback data if file doesn't exist
        return pd.DataFrame([{
            "bedrooms": 3, "bathrooms": 2, "sqft_living": 1800, "sqft_lot": 5000,
            "floors": 1, "waterfront": 0, "view": 0, "condition": 3, "grade": 7,
            "sqft_above": 1700, "sqft_basement": 100, "yr_built": 1995,
            "yr_renovated": 0, "lat": 47.5, "long": -122.3,
            "sqft_living15": 1600, "sqft_lot15": 5000, "zipcode": "98178"
        }])


def test_health_endpoint() -> None:
    """Test the health endpoint."""
    print("\n=== Testing Health Endpoint ===")
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
    except Exception as e:
        print(f"Error: {e}")


def test_metrics_endpoint() -> None:
    """Test the metrics endpoint."""
    print("\n=== Testing Metrics Endpoint ===")
    try:
        response = requests.get(f"{API_BASE_URL}/metrics", timeout=5)
        print(f"Status Code: {response.status_code}")
        print("Metrics (first 500 chars):")
        print(response.text[:500] + "..." if len(response.text) > 500 else response.text)
    except Exception as e:
        print(f"Error: {e}")


def test_predict_full(sample_data: pd.DataFrame) -> None:
    """Test the full prediction endpoint with complete data."""
    print("\n=== Testing Full Prediction Endpoint ===")
    
    sample = sample_data.iloc[0].to_dict()
    print(f"Input data: {json.dumps(sample, indent=2)}")
    
    try:
        response = requests.post(f"{API_BASE_URL}/predict", json=sample, timeout=10)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Prediction: ${result['predicted_price']:,.2f}")
            print(f"Model Version: {result['model_version']}")
            print(f"Timestamp: {result['timestamp']}")
        else:
            print(f"Error Response: {response.text}")
    except Exception as e:
        print(f"Error: {e}")


def test_predict_minimal(sample_data: pd.DataFrame) -> None:
    """Test the minimal prediction endpoint with reduced feature set."""
    print("\n=== Testing Minimal Prediction Endpoint ===")
    
    sample = sample_data.iloc[0].to_dict()
    # Extract only minimal required fields
    minimal_fields = ['bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 
                     'floors', 'sqft_above', 'sqft_basement', 'zipcode']
    minimal_sample = {k: sample[k] for k in minimal_fields if k in sample}
    
    print(f"Input data: {json.dumps(minimal_sample, indent=2)}")
    
    try:
        response = requests.post(f"{API_BASE_URL}/predict-minimal", json=minimal_sample, timeout=10)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Prediction: ${result['predicted_price']:,.2f}")
            print(f"Model Version: {result['model_version']}")
            print(f"Timestamp: {result['timestamp']}")
        else:
            print(f"Error Response: {response.text}")
    except Exception as e:
        print(f"Error: {e}")


def test_batch_predictions(sample_data: pd.DataFrame, num_samples: int = 3) -> None:
    """Test batch predictions on multiple samples."""
    print(f"\n=== Testing Batch Predictions ({num_samples} samples) ===")
    
    results = []
    for i, (_, row) in enumerate(sample_data.head(num_samples).iterrows()):
        print(f"\nSample {i+1}:")
        sample = row.to_dict()
        
        try:
            response = requests.post(f"{API_BASE_URL}/predict", json=sample, timeout=10)
            if response.status_code == 200:
                result = response.json()
                prediction = result['predicted_price']
                print(f"  Zipcode: {sample.get('zipcode', 'N/A')}")
                print(f"  Bedrooms: {sample.get('bedrooms', 'N/A')}")
                print(f"  Sqft Living: {sample.get('sqft_living', 'N/A'):,}")
                print(f"  Predicted Price: ${prediction:,.2f}")
                results.append(prediction)
            else:
                print(f"  Error: {response.status_code} - {response.text}")
                results.append(None)
        except Exception as e:
            print(f"  Error: {e}")
            results.append(None)
    
    # Summary
    valid_results = [r for r in results if r is not None]
    if valid_results:
        print(f"\nBatch Summary:")
        print(f"  Successful predictions: {len(valid_results)}/{num_samples}")
        print(f"  Price range: ${min(valid_results):,.2f} - ${max(valid_results):,.2f}")
        print(f"  Average price: ${sum(valid_results)/len(valid_results):,.2f}")


def test_reload_model() -> None:
    """Test the model reload endpoint."""
    print("\n=== Testing Model Reload Endpoint ===")
    
    try:
        response = requests.post(f"{API_BASE_URL}/reload-model", timeout=15)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Response: {json.dumps(result, indent=2)}")
        else:
            print(f"Error Response: {response.text}")
    except Exception as e:
        print(f"Error: {e}")


def test_error_cases() -> None:
    """Test various error scenarios."""
    print("\n=== Testing Error Cases ===")
    
    # Test with invalid zipcode
    print("\n1. Invalid Zipcode Test:")
    invalid_sample = {
        "bedrooms": 3, "bathrooms": 2, "sqft_living": 1800, "sqft_lot": 5000,
        "floors": 1, "sqft_above": 1700, "sqft_basement": 100, "zipcode": "00000"
    }
    
    try:
        response = requests.post(f"{API_BASE_URL}/predict-minimal", json=invalid_sample, timeout=5)
        print(f"Status Code: {response.status_code} (expected: 400)")
        print(f"Response: {response.text}")
    except Exception as e:
        print(f"Error: {e}")
    
    # Test with missing required fields
    print("\n2. Missing Required Fields Test:")
    incomplete_sample = {"bedrooms": 3, "bathrooms": 2}
    
    try:
        response = requests.post(f"{API_BASE_URL}/predict-minimal", json=incomplete_sample, timeout=5)
        print(f"Status Code: {response.status_code} (expected: 422)")
        print(f"Response: {response.text[:200]}...")
    except Exception as e:
        print(f"Error: {e}")


def interactive_test() -> None:
    """Allow user to input custom data for testing."""
    print("\n=== Interactive Testing ===")
    print("Enter custom house data for prediction:")
    
    try:
        bedrooms = float(input("Bedrooms (default 3): ") or "3")
        bathrooms = float(input("Bathrooms (default 2): ") or "2")
        sqft_living = float(input("Sqft Living (default 1800): ") or "1800")
        sqft_lot = float(input("Sqft Lot (default 5000): ") or "5000")
        floors = float(input("Floors (default 1): ") or "1")
        sqft_above = float(input("Sqft Above (default 1700): ") or "1700")
        sqft_basement = float(input("Sqft Basement (default 100): ") or "100")
        zipcode = input("Zipcode (default 98178): ") or "98178"
        
        custom_sample = {
            "bedrooms": bedrooms, "bathrooms": bathrooms, "sqft_living": sqft_living,
            "sqft_lot": sqft_lot, "floors": floors, "sqft_above": sqft_above,
            "sqft_basement": sqft_basement, "zipcode": zipcode
        }
        
        print(f"\nSending request with: {json.dumps(custom_sample, indent=2)}")
        
        response = requests.post(f"{API_BASE_URL}/predict-minimal", json=custom_sample, timeout=10)
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"Predicted Price: ${result['predicted_price']:,.2f}")
            print(f"Model Version: {result['model_version']}")
        else:
            print(f"Error: {response.text}")
            
    except KeyboardInterrupt:
        print("\nInteractive test cancelled.")
    except Exception as e:
        print(f"Error in interactive test: {e}")


def main() -> None:
    """Main function with interactive menu."""
    print("🏠 Housing Price Prediction API Tester")
    print("=" * 50)
    
    # Load sample data once
    try:
        sample_data = load_sample_data()
        print(f"Loaded {len(sample_data)} sample records")
    except Exception as e:
        print(f"Error loading sample data: {e}")
        return
    
    while True:
        print("\n" + "=" * 50)
        print("Choose a test option:")
        print("1. Test Health Endpoint")
        print("2. Test Metrics Endpoint") 
        print("3. Test Full Prediction (single sample)")
        print("4. Test Minimal Prediction (single sample)")
        print("5. Test Batch Predictions (3 samples)")
        print("6. Test Model Reload")
        print("7. Test Error Cases")
        print("8. Interactive Custom Test")
        print("9. Run All Tests")
        print("0. Exit")
        print("=" * 50)
        
        try:
            choice = input("Enter your choice (0-9): ").strip()
            
            if choice == "0":
                print("Goodbye! 👋")
                break
            elif choice == "1":
                test_health_endpoint()
            elif choice == "2":
                test_metrics_endpoint()
            elif choice == "3":
                test_predict_full(sample_data)
            elif choice == "4":
                test_predict_minimal(sample_data)
            elif choice == "5":
                test_batch_predictions(sample_data)
            elif choice == "6":
                test_reload_model()
            elif choice == "7":
                test_error_cases()
            elif choice == "8":
                interactive_test()
            elif choice == "9":
                print("\n🚀 Running All Tests...")
                test_health_endpoint()
                test_metrics_endpoint()
                test_predict_full(sample_data)
                test_predict_minimal(sample_data)
                test_batch_predictions(sample_data)
                test_reload_model()
                test_error_cases()
                print("\n✅ All tests completed!")
            else:
                print("Invalid choice. Please enter a number between 0-9.")
                
        except KeyboardInterrupt:
            print("\n\nExiting... 👋")
            break
        except Exception as e:
            print(f"Unexpected error: {e}")


if __name__ == "__main__":
    main()