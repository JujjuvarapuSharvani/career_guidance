AI Career Guidance System (10th / 12th / UG / PG)

Project Description  
This project is an AI based career guidance system that helps students choose the right academic stream after 10th, suitable degree after 12th, and possible career paths after graduation. The system uses machine learning models and natural language processing to provide personalized recommendations based on student marks, skills, and interests. Explainable AI techniques are included to show how predictions are made.

Objectives  
The main objectives of this project are to predict the suitable stream after 10th, recommend the appropriate degree after 12th, suggest careers based on skills and interests, provide explanation for predictions using SHAP and LIME, and evaluate model performance using confusion matrices.

System Features  

After 10th Recommendation  
The system predicts the most suitable stream such as Science, Commerce, or Arts using marks in Mathematics, Science, English, and Social Studies. Random Forest and XGBoost classification models are used.

After 12th Recommendation  
The system predicts the academic level as High, Medium, or Low based on 1st year and 2nd year marks. High level corresponds to professional degrees such as B.Tech or MBBS. Medium level corresponds to degrees such as BBA, BCA, or B.Sc. Low level corresponds to diploma or vocational courses.

UG and PG Career Recommendation  
The system recommends careers based on user entered skills and interests. It uses sentence embeddings and cosine similarity to match the user profile with career descriptions and returns the most relevant careers with scores.

Explainable AI  
SHAP is used to show which subjects influence stream prediction the most.  
LIME is used to explain individual prediction decisions for a student.

Model Evaluation  
Confusion matrices are generated for 10th and 12th prediction models using Random Forest and XGBoost to evaluate classification performance and accuracy.

Datasets  
StudentsPerformance.csv is used for 10th level prediction.  
student-por12th.csv is used for 12th level prediction.  
Data_finalug.csv is used for career recommendation.

Technologies Used  
Python  
Scikit-learn  
XGBoost  
Sentence Transformers  
SHAP  
LIME  
Gradio  
Pandas  
NumPy  
Matplotlib  
Seaborn  

How to Run  
Place all dataset files in the Colab content directory.  
Install required libraries using pip install command.  
Run the complete Colab cell containing the pipeline code.  
The system will train models, generate explanations, and launch the Gradio interface.  
A public link will be generated to access the application.

Artifacts Generated  
The system saves trained models, scalers, encoders, SHAP plots, LIME explanation, and confusion matrices inside the artifacts folder.

Application  
This system can be used for school career counseling, academic guidance platforms, educational applications, and student advisory systems.

Author  
Sharvani Jujjuvarapu  
B.Tech Computer Science Engineering  
AI Career Guidance Project

License  
This project is for educational and research purposes.
