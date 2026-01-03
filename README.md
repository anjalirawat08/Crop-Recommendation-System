# Crop Recommendation System

This project implements a machine learning–based crop recommendation system
that predicts the most suitable crop based on soil nutrients and environmental
conditions. The goal is to support data-driven decision-making in agriculture.

The project follows a clean machine learning workflow by separating
model evaluation and application deployment.

---

## Dataset

The dataset contains agricultural and environmental features used to
recommend appropriate crops.

Key features include:
- Soil nutrients (such as Nitrogen, Phosphorus, Potassium)
- Temperature
- Humidity
- Soil pH
- Rainfall

Target variable:
- Crop label (recommended crop)

Dataset file:
- 'Crop_recommendationV2.xlsx'

---

## Model Evaluation

Model evaluation is performed separately using a Jupyter Notebook to
assess the predictive performance of different machine learning models.

Steps involved:
- Data preprocessing and label encoding
- Train–test split
- Feature scaling
- Training and evaluating multiple models
- Performance comparison using accuracy and classification metrics

Models evaluated:
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

Among the evaluated models, Random Forest demonstrated the best overall
performance and was selected for deployment.

Evaluation notebook:
- 'model_evaluation.ipynb'

---

## Application Deployment

A standalone graphical user interface (GUI) application was developed
using Python to provide real-time crop recommendations.

Features of the application:
- User-friendly input interface
- Accepts soil and environmental parameters
- Predicts and displays the recommended crop

The application focuses on usability and prediction and does not include
model evaluation metrics.

Application file:
- 'crop_gui_app.py'

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Tkinter
- Jupyter Notebook

---

## Conclusion

This project demonstrates the practical application of machine learning
in agriculture by combining proper model evaluation with a deployable,
user-facing application. The separation of evaluation and deployment
follows standard machine learning best practices.
