import pdfplumber
import spacy
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import pandas as pd
import os
import re
from collections import Counter

# Load NLP models
nltk.download('punkt')
nltk.download('stopwords')
nlp = spacy.load('en_core_web_sm')

# Predefined skills lists
TECHNICAL_SKILLS = [
    'python', 'java', 'javascript', 'c++', 'c#', 'html', 'css', 'sql', 'mysql', 'postgresql',
    'mongodb', 'react', 'angular', 'vue', 'node.js', 'django', 'flask', 'spring', 'hibernate',
    'machine learning', 'data science', 'tensorflow', 'pytorch', 'pandas', 'numpy', 'scikit-learn',
    'aws', 'azure', 'docker', 'kubernetes', 'git', 'linux', 'windows', 'api', 'rest', 'graphql'
]

SOFT_SKILLS = [
    'communication', 'leadership', 'teamwork', 'problem solving', 'time management',
    'adaptability', 'creativity', 'critical thinking', 'emotional intelligence', 'project management'
]

TOOLS = [
    'vscode', 'jupyter', 'postman', 'git', 'docker', 'jenkins', 'slack', 'jira', 'confluence'
]

# Expanded job data with required skills
job_data = pd.DataFrame({
    'description': [
        'Software engineer with Python, Java, and web development skills.',
        'Data scientist with machine learning, Python, and statistics.',
        'Marketing manager with social media and analytics experience.',
        'Nurse with patient care and medical knowledge.',
        'DevOps engineer with AWS, Docker, and CI/CD experience.',
        'Product manager with agile, analytics, and stakeholder management.'
    ],
    'job_title': ['Software Engineer', 'Data Scientist', 'Marketing Manager', 'Nurse', 'DevOps Engineer', 'Product Manager'],
    'required_skills': [
        ['python', 'java', 'html', 'css', 'javascript', 'git'],
        ['python', 'machine learning', 'pandas', 'numpy', 'scikit-learn', 'tensorflow'],
        ['communication', 'analytics', 'social media', 'creativity'],
        ['patient care', 'medical knowledge', 'communication'],
        ['aws', 'docker', 'kubernetes', 'linux', 'git', 'jenkins'],
        ['agile', 'project management', 'communication', 'analytics', 'leadership']
    ],
    'match_reason': [
        'Strong programming and web development background',
        'Experience with data analysis and ML frameworks',
        'Marketing and communication skills',
        'Healthcare and patient care experience',
        'Cloud and containerization expertise',
        'Project management and stakeholder skills'
    ]
})

# Train a simple model
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(job_data['description'])
y = job_data['job_title']
model = MultinomialNB()
model.fit(X, y)

def extract_text_from_pdf(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        text = ''
        for page in pdf.pages:
            text += page.extract_text()
    return text

def extract_skills(text):
    text_lower = text.lower()
    technical = [skill for skill in TECHNICAL_SKILLS if skill in text_lower]
    soft = [skill for skill in SOFT_SKILLS if skill in text_lower]
    tools = [tool for tool in TOOLS if tool in text_lower]
    return {'technical': technical, 'soft': soft, 'tools': tools}

def predict_job(resume_text, top_n=3):
    resume_vector = vectorizer.transform([resume_text])
    probabilities = model.predict_proba(resume_vector)[0]
    top_indices = probabilities.argsort()[-top_n:][::-1]
    recommendations = []
    for idx in top_indices:
        role = job_data.iloc[idx]['job_title']
        match_reason = job_data.iloc[idx]['match_reason']
        required_skills = job_data.iloc[idx]['required_skills']
        recommendations.append({
            'role': role,
            'match_reason': match_reason,
            'required_skills': required_skills
        })
    return recommendations

def find_skill_gaps(user_skills, job_recommendations):
    gaps = []
    all_user_skills = user_skills['technical'] + user_skills['soft'] + user_skills['tools']
    for rec in job_recommendations:
        role = rec['role']
        required = rec['required_skills']
        missing = [skill for skill in required if skill not in all_user_skills]
        if missing:
            learning_path = [f"Learn {skill} through online courses (Coursera, Udemy)" for skill in missing]
            gaps.append({
                'role': role,
                'missing_skills': missing,
                'learning_path': learning_path
            })
    return gaps

def calculate_resume_score(text, skills):
    score_breakdown = {'skills': 0, 'experience': 0, 'projects': 0, 'formatting': 0, 'ats_optimization': 0}
    
    # Skills (30 points)
    total_skills = len(skills['technical']) + len(skills['soft']) + len(skills['tools'])
    score_breakdown['skills'] = min(total_skills * 3, 30)
    
    # Experience (30 points)
    exp_keywords = ['experience', 'worked', 'developed', 'managed', 'led']
    exp_count = sum(1 for kw in exp_keywords if kw in text.lower())
    score_breakdown['experience'] = min(exp_count * 6, 30)
    
    # Projects (20 points)
    if 'project' in text.lower():
        score_breakdown['projects'] = 20
    else:
        score_breakdown['projects'] = 10  # Assume some projects if experience mentioned
    
    # Formatting (10 points)
    formatting_indicators = ['\n', '•', '-', 'education', 'skills', 'experience']
    format_score = sum(1 for ind in formatting_indicators if ind in text.lower())
    score_breakdown['formatting'] = min(format_score * 2, 10)
    
    # ATS Optimization (10 points)
    ats_keywords = ['python', 'javascript', 'sql', 'git', 'communication', 'teamwork']
    ats_count = sum(1 for kw in ats_keywords if kw in text.lower())
    score_breakdown['ats_optimization'] = min(ats_count * 2, 10)
    
    total = sum(score_breakdown.values())
    return {'total': total, 'breakdown': score_breakdown}

def get_resume_feedback(text, skills, score):
    strengths = []
    improvements = []
    
    if len(skills['technical']) > 0:
        strengths.append("Strong technical skill set demonstrated")
    if len(skills['soft']) > 0:
        strengths.append("Good soft skills for team collaboration")
    if score['total'] > 70:
        strengths.append("Well-structured resume with high ATS compatibility")
    
    if len(text.split()) < 200:
        improvements.append("Add more detailed descriptions of your experience and achievements")
    if len(skills['technical']) + len(skills['soft']) < 5:
        improvements.append("Include more specific skills relevant to your target job roles")
    if score['breakdown']['formatting'] < 5:
        improvements.append("Improve resume formatting with clear sections and bullet points")
    if score['breakdown']['ats_optimization'] < 5:
        improvements.append("Optimize for ATS by including relevant keywords from job descriptions")
    if not re.search(r'\b\d{4}\b', text):
        improvements.append("Include specific dates for your work experience and education")
    
    return {'strengths': strengths, 'improvements': improvements}

def analyze_resume(resume_text):
    skills = extract_skills(resume_text)
    job_recommendations = predict_job(resume_text)
    skill_gaps = find_skill_gaps(skills, job_recommendations)
    score = calculate_resume_score(resume_text, skills)
    feedback = get_resume_feedback(resume_text, skills, score)
    
    return {
        "skills": skills,
        "job_recommendations": job_recommendations,
        "skill_gaps": skill_gaps,
        "resume_feedback": feedback,
        "resume_score": score
    }

from flask import Flask, request, render_template_string
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Resume Analyzer - Job Prediction System</title>
    <style>
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        .container {
            background: white;
            border-radius: 10px;
            padding: 30px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            margin: 20px auto;
        }
        h1 {
            text-align: center;
            color: #2c3e50;
            margin-bottom: 30px;
            font-size: 2.5em;
        }
        h2 {
            color: #34495e;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
            margin-top: 40px;
        }
        h3 {
            color: #2c3e50;
            margin-top: 30px;
        }
        .upload-section {
            background: #f8f9fa;
            border: 2px dashed #dee2e6;
            border-radius: 8px;
            padding: 30px;
            text-align: center;
            margin: 20px 0;
        }
        .upload-section input[type="file"] {
            margin: 10px 0;
        }
        textarea {
            width: 100%;
            padding: 15px;
            border: 1px solid #ddd;
            border-radius: 5px;
            font-family: inherit;
            font-size: 14px;
            margin: 10px 0;
        }
        input[type="submit"] {
            background: linear-gradient(45deg, #3498db, #2980b9);
            color: white;
            padding: 15px 30px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 16px;
            font-weight: bold;
            transition: transform 0.2s;
        }
        input[type="submit"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
        }
        .score {
            font-size: 2em;
            font-weight: bold;
            color: #27ae60;
            text-align: center;
            margin: 20px 0;
        }
        .skills {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin: 15px 0;
        }
        .skill-tag {
            background: #3498db;
            color: white;
            padding: 5px 10px;
            border-radius: 15px;
            font-size: 14px;
        }
        .soft-skill {
            background: #e74c3c;
        }
        .job-role {
            background: #f39c12;
            color: white;
            padding: 10px 15px;
            border-radius: 5px;
            display: inline-block;
            margin: 10px 10px 10px 0;
        }
        .suggestions {
            background: #ecf0f1;
            padding: 20px;
            border-radius: 5px;
            margin: 20px 0;
        }
        .suggestions ul {
            margin: 0;
            padding-left: 20px;
        }
        .suggestions li {
            margin: 10px 0;
        }
        .no-gaps {
            color: #27ae60;
            font-weight: bold;
        }
        .footer {
            text-align: center;
            margin-top: 40px;
            color: #7f8c8d;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎯 Resume Analyzer & Job Predictor</h1>
        
        <div class="upload-section">
            <h3>Upload Your Resume</h3>
            <form method="post" enctype="multipart/form-data">
                <input type="file" name="resume_file" accept=".pdf"><br><br>
                <strong>OR</strong><br><br>
                <textarea name="resume_text" rows="10" placeholder="Paste your resume text here..."></textarea><br>
                <input type="submit" value="🔍 Analyze My Resume">
            </form>
        </div>
        
        {% if analysis %}
        <div class="results">
            <h2>📊 Analysis Results</h2>
            
            <div class="score">
                Resume Score: {{ analysis.resume_score.total }}/100
            </div>
            
            <h3>🛠️ Extracted Skills</h3>
            <div class="skills">
                {% for skill in analysis.skills.technical %}
                <span class="skill-tag">{{ skill }}</span>
                {% endfor %}
                {% for skill in analysis.skills.soft %}
                <span class="skill-tag soft-skill">{{ skill }}</span>
                {% endfor %}
                {% for skill in analysis.skills.tools %}
                <span class="skill-tag" style="background: #9b59b6;">{{ skill }}</span>
                {% endfor %}
            </div>
            
            <h3>💼 Recommended Job Roles</h3>
            {% for rec in analysis.job_recommendations %}
            <div class="job-role">
                <strong>{{ rec.role }}</strong><br>
                <small>{{ rec.match_reason }}</small>
            </div>
            {% endfor %}
            
            <h3>🎯 Skill Gaps</h3>
            {% if analysis.skill_gaps %}
            {% for gap in analysis.skill_gaps %}
            <div class="gap-item">
                <strong>{{ gap.role }}:</strong> Missing {{ ', '.join(gap.missing_skills) }}<br>
                <small>Learning path: {{ ', '.join(gap.learning_path) }}</small>
            </div>
            {% endfor %}
            {% else %}
            <p class="no-gaps">✅ No skill gaps identified!</p>
            {% endif %}
            
            <h3>📈 Resume Feedback</h3>
            <div class="suggestions">
                <strong>Strengths:</strong>
                <ul>
                {% for strength in analysis.resume_feedback.strengths %}
                    <li>{{ strength }}</li>
                {% endfor %}
                </ul>
                <strong>Improvements:</strong>
                <ul>
                {% for imp in analysis.resume_feedback.improvements %}
                    <li>{{ imp }}</li>
                {% endfor %}
                </ul>
            </div>
        </div>
        {% endif %}
        
        <div class="footer">
            <p>Built with ❤️ using Python, Flask, and Machine Learning</p>
        </div>
    </div>
</body>
</html>
"""

@app.route('/', methods=['GET', 'POST'])
def index():
    analysis = None
    if request.method == 'POST':
        resume_text = request.form.get('resume_text', '')
        if 'resume_file' in request.files:
            file = request.files['resume_file']
            if file.filename != '':
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                resume_text = extract_text_from_pdf(filepath)
                os.remove(filepath)  # Clean up
        if resume_text:
            analysis = analyze_resume(resume_text)
    return render_template_string(HTML_TEMPLATE, analysis=analysis)

if __name__ == "__main__":
    # For command line testing
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'web':
        app.run(debug=True)
    else:
        # Sample resume text for testing
        text = """
        John Doe
        Email: john.doe@example.com
        Phone: 1234567890
        
        Education:
        Bachelor of Science in Computer Science, 2020
        
        Experience:
        Software Engineer at Tech Corp, 2020-Present
        - Developed web applications using Python, Django, and React
        - Worked with SQL databases and APIs
        
        Skills:
        Python, JavaScript, HTML, CSS, SQL, Git, Teamwork, Problem Solving
        """
        
        analysis = analyze_resume(text)
        
        print("=== Resume Analysis ===")
        print(f"Resume Score: {analysis['resume_score']['total']}/100")
        print("\nExtracted Skills:")
        print(f"Technical: {', '.join(analysis['skills']['technical'])}")
        print(f"Soft: {', '.join(analysis['skills']['soft'])}")
        print(f"Tools: {', '.join(analysis['skills']['tools'])}")
        print(f"\nRecommended Job Roles:")
        for rec in analysis['job_recommendations']:
            print(f"- {rec['role']}: {rec['match_reason']}")
        print(f"\nSkill Gaps:")
        for gap in analysis['skill_gaps']:
            print(f"- {gap['role']}: Missing {', '.join(gap['missing_skills'])}")
        print("\nResume Feedback:")
        print("Strengths:")
        for strength in analysis['resume_feedback']['strengths']:
            print(f"- {strength}")
        print("Improvements:")
        for imp in analysis['resume_feedback']['improvements']:
            print(f"- {imp}")