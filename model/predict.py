import pickle
import pandas as pd

# import the ml model and read it as rb readbinary
with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)

# mlflow me modelregistry automatically track karta ha kay model ka konsa version ha
MODEL_VERSION = '1.0.0' # we should extract it from MLFLOW

# get class label from model (important for matching probabilities to class names)
class_labels = model.classes_.tolist() # it gives the names of output classes our output classes names are high medium low

def predict_output(user_input: dict):
    df = pd.DataFrame([user_input])

    predicted_class = model.predict(df)[0]

    # get probabilities of all classes
    probabilities = model.predict_proba(df)[0]
    confidence = max(probabilities)
    # create mapping: {class_name: probability}
    class_probs = dict(zip(class_labels, map(lambda p: round(p, 4), probabilities)))

    return {
        "predicted_category": predicted_class,
        "confidence": round(confidence, 4),
        'class_probabilities': class_probs
    }