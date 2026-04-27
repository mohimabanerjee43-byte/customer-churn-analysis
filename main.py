from src.data_preprocessing import preprocess
from src.model_training import train_model
from src.evaluate import evaluate

def main():
    path = "data/churndata.csv"   # ✅ updated filename

    print("Step 1: Loading & cleaning data...")
    df = preprocess(path)

    print("Step 2: Training model...")
    model, X_test, y_test = train_model(df)

    print("Step 3: Evaluating model...")
    evaluate(model, X_test, y_test)

if __name__ == "__main__":
    main()