# Job Prediction and Resume Analyzer

This project analyzes resumes and provides comprehensive career insights including skill extraction, job recommendations, skill gaps, resume improvements, and an ATS-style resume score.

## Features

- Extract text from PDF resumes
- Identify technical and soft skills using NLP
- Predict suitable job roles using machine learning
- Identify skill gaps for target job roles
- Provide resume improvement suggestions
- Calculate a resume score out of 100 (ATS-style)

## Installation

1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Download spacy model: `python -m spacy download en_core_web_sm`

## Usage

### Command Line
Run the main script: `python main.py`

### Web Interface
Run the web app: `python main.py web`

Then open http://127.0.0.1:5000/ in your browser to access the modern, responsive website.

The web interface features:
- Clean, professional design with gradient backgrounds
- Drag-and-drop PDF upload or text input
- Color-coded skill tags (technical in blue, soft skills in red)
- Visual resume score display
- Organized sections for all analysis results
- Mobile-responsive layout

## Features

- **Resume Upload**: Support for PDF files and direct text input
- **Skill Extraction**: Automatic identification of technical and soft skills
- **Job Prediction**: ML-powered job role recommendations
- **Gap Analysis**: Identifies missing skills for target positions
- **Resume Scoring**: ATS-style scoring out of 100
- **Improvement Tips**: Actionable suggestions for resume enhancement

Update the resume_path in main.py to your resume PDF.

## Requirements

- Python 3.8+
- PDF resumes
- Trained on sample data; for better results, use a larger dataset