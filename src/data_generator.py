import pandas as pd
import numpy as np
import os

def generate_student_data(num_records=5000):
    np.random.seed(42)
    
    print(f"Generating {num_records} synthetic student records...")
    
    # 1. Study Hours (0 to 40 hours per week)
    study_hours = np.random.normal(loc=15, scale=8, size=num_records)
    study_hours = np.clip(study_hours, 0, 40)
    
    # 2. Attendance Rate (50% to 100%)
    attendance = np.random.normal(loc=85, scale=10, size=num_records)
    attendance = np.clip(attendance, 50, 100)
    
    # 3. Previous Grades (0 to 100)
    # Correlated with study hours and attendance
    prev_grades = (study_hours * 1.5) + (attendance * 0.4) + np.random.normal(loc=0, scale=10, size=num_records)
    prev_grades = np.clip(prev_grades, 0, 100)
    
    # 4. Participation Score (0 to 100)
    participation = (attendance * 0.7) + np.random.normal(loc=10, scale=15, size=num_records)
    participation = np.clip(participation, 0, 100)
    
    # 5. Extracurricular Activities (Binary 0 or 1)
    extracurricular = np.random.choice([0, 1], size=num_records, p=[0.4, 0.6])
    
    # 6. Sleep Hours (4 to 10 hours)
    sleep_hours = np.random.normal(loc=7, scale=1.5, size=num_records)
    sleep_hours = np.clip(sleep_hours, 4, 10)
    
    # 7. Parent Involvement (Low: 0, Medium: 1, High: 2)
    parent_involvement = np.random.choice([0, 1, 2], size=num_records, p=[0.2, 0.5, 0.3])

    # Calculate Final Score with realistic correlations
    # A bit of noise added to make it realistic for ML
    final_score = (
        (study_hours * 1.2) + 
        (attendance * 0.45) + 
        (prev_grades * 0.3) + 
        (participation * 0.15) + 
        (extracurricular * 3) + 
        (sleep_hours * 2) + 
        (parent_involvement * 4) +
        np.random.normal(loc=-20, scale=8, size=num_records) # Base adjustment and noise
    )
    final_score = np.clip(final_score, 0, 100)
    
    # Performance Category
    def categorize_score(score):
        if score >= 85:
            return 'High Achiever'
        elif score >= 65:
            return 'Average'
        else:
            return 'At Risk'
            
    categories = [categorize_score(s) for s in final_score]
    
    # Create DataFrame
    df = pd.DataFrame({
        'Study_Hours_Per_Week': np.round(study_hours, 1),
        'Attendance_Rate': np.round(attendance, 1),
        'Previous_Grades': np.round(prev_grades, 1),
        'Participation_Score': np.round(participation, 1),
        'Extracurricular_Activities': extracurricular,
        'Sleep_Hours_Per_Night': np.round(sleep_hours, 1),
        'Parent_Involvement': parent_involvement,
        'Final_Score': np.round(final_score, 1),
        'Performance_Category': categories
    })
    
    # Ensure output directory exists
    os.makedirs('../data', exist_ok=True)
    df.to_csv('../data/student_data.csv', index=False)
    print("Data successfully generated and saved to 'data/student_data.csv'")
    
    return df

if __name__ == "__main__":
    # If run from the src folder, it saves to ../data
    # Let's make sure it handles paths correctly based on CWD
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    df = generate_student_data(5000)
    df.to_csv(os.path.join(data_dir, 'student_data.csv'), index=False)
    print("Sample Data:")
    print(df.head())
