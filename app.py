import os
import pickle
import re
import numpy as np
from io import BytesIO
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
from pdfminer.pdfpage import PDFPage
from pdfminer.high_level import extract_text
from docx import Document
import json
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ------------------ NLTK Setup ------------------ #
nltk.download('punkt')  # tokenizers
nltk.download('wordnet')
nltk.download('stopwords')
nltk.download('omw-1.4')

nltk.data.path.append("C:/Users/HP/AppData/Roaming/nltk_data") 

# ------------------ Flask Setup ------------------ #
app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB

# ------------------ Allowed File Extensions ------------------ #
ALLOWED_EXTENSIONS = {'pdf', 'docx'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ------------------ Load ML Model ------------------ #
with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('model/vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

with open('model/label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)

with open('model/category_keywords.json', 'r') as f:
    category_keywords = json.load(f)

with open('model/train_labels.pkl', 'rb') as f:
    y_train = pickle.load(f)
y_train = np.array(y_train) 


# ------------------ Text Preprocessing ------------------ #
def clean_text(text):
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^A-Za-z\s]', '', text)
    text = text.lower()

    try:
        words = nltk.word_tokenize(text)
    except LookupError:
        nltk.download('punkt')
        words = nltk.word_tokenize(text)

    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

    return ' '.join(words)


def score_resume(resume_text, predicted_category):
    resume_text = resume_text.lower()

    # Keyword Match Score (40%)
    keywords = category_keywords.get(str(predicted_category), [])
    keyword_hits = sum(1 for word in keywords if word in resume_text)
    keyword_score = (keyword_hits / len(keywords)) * 40 if keywords else 0

    # Resume Length Score (30%)
    word_count = len(resume_text.split())
    length_score = 30 if 500 <= word_count <= 1500 else (15 if 300 <= word_count <= 499 else 5)

    # Section Score (30%)
    sections = ['education', 'experience', 'skills', 'projects']
    section_hits = sum(1 for s in sections if s in resume_text)
    section_score = (section_hits / len(sections)) * 30

    return round(keyword_score + length_score + section_score, 2)


def get_suggestions(resume_text, predicted_category):
    resume_text = resume_text.lower()
    suggestions = []

    for section in ['education', 'experience', 'skills', 'projects']:
        if section not in resume_text:
            suggestions.append(f"Add a '{section.title()}' section.")

    for word in category_keywords.get(str(predicted_category), []):
        if word not in resume_text:
            suggestions.append(f"Include the keyword '{word}' for relevance.")

    if len(resume_text.split()) < 300:
        suggestions.append("The resume is quite short. Add more detail.")
    elif len(resume_text.split()) > 2000:
        suggestions.append("The resume is very long. Consider trimming it.")

    return suggestions


# ------------------ File Text Extraction ------------------ #
def extract_text_from_pdf(path):
    try:
        with open(path, 'rb') as f:
            total_pages = sum(1 for _ in PDFPage.get_pages(f))
        all_text = ""
        for page_num in range(total_pages):
            page_text = extract_text(path, page_numbers=[page_num])
            all_text += f"\n\n--- Page {page_num + 1} ---\n\n{page_text}"
        return all_text.strip()
    except Exception as e:
        print(f"[ERROR] PDF extraction failed: {e}")
        return ""


def extract_text_from_docx(path):
    try:
        doc = Document(path)
        full_text = "\n".join([p.text for p in doc.paragraphs])
        return full_text
    except Exception as e:
        print(f"[ERROR] DOCX extraction failed: {e}")
        return ""


# ------------------ Routes ------------------ #
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'resume' not in request.files:
        return "No file uploaded", 400

    file = request.files['resume']
    if file.filename == '':
        return "No selected file", 400

    if file.content_length and file.content_length > MAX_FILE_SIZE:
        return "File too large. Maximum 5MB allowed.", 400

    if not allowed_file(file.filename):
        return "Unsupported file format. Only PDF and DOCX allowed.", 400

    filename = secure_filename(file.filename)
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    ext = os.path.splitext(filename)[1].lower()
    if ext == '.pdf':
        text = extract_text_from_pdf(filepath)
    elif ext == '.docx':
        text = extract_text_from_docx(filepath)

    cleaned = clean_text(text)
    transformed = vectorizer.transform([cleaned])
    predicted_class_index = model.predict(transformed)[0]
    prediction = label_encoder.inverse_transform([predicted_class_index])[0]

        # Get neighbors from KNN
    distances, indices = model.kneighbors(transformed)
    neighbor_labels_encoded = [y_train[i] for i in indices[0]]
    neighbor_labels = label_encoder.inverse_transform(neighbor_labels_encoded)

    # Zip labels and distances
    raw_neighbors = list(zip(neighbor_labels, distances[0]))

    # Deduplicate: keep closest distance for each category
    neighbor_info = {}
    for label, dist in raw_neighbors:
        if label not in neighbor_info or dist < neighbor_info[label]:
            neighbor_info[label] = dist

    # Convert back to list of tuples for template
    neighbor_info = [(label, dist) for label, dist in neighbor_info.items()]



    score = score_resume(cleaned, prediction)
    suggestions = get_suggestions(cleaned, prediction)

        # Delete the uploaded file
    if os.path.exists(filepath):
        os.remove(filepath)


    return render_template(
        'result.html',
        prediction=prediction,
        cleaned_resume=cleaned,
        neighbors=neighbor_info,
        score=score,
        suggestions=suggestions
    )


@app.route('/bulk', methods=['GET'])
def bulk():
    return render_template('bulk.html')


@app.route('/bulk_predict', methods=['POST'])
def bulk_predict():
    if 'resumes' not in request.files:
        return "No files uploaded", 400

    files = request.files.getlist('resumes')
    results = []

    for file in files:
        if file.filename == '':
            continue

        if file.content_length and file.content_length > MAX_FILE_SIZE:
            continue  # skip files >5MB

        if not allowed_file(file.filename):
            continue  # skip invalid files

        filename = secure_filename(file.filename)
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        ext = os.path.splitext(filename)[1].lower()
        if ext == '.pdf':
            text = extract_text_from_pdf(filepath)
        elif ext == '.docx':
            text = extract_text_from_docx(filepath)

        cleaned = clean_text(text)
        transformed = vectorizer.transform([cleaned])
        predicted_class_index = model.predict(transformed)[0]
        prediction = label_encoder.inverse_transform([predicted_class_index])[0]
        score = score_resume(cleaned, prediction)

        # after processing
        if os.path.exists(filepath):
            os.remove(filepath)
        results.append({
            'filename': filename,
            'score': score,
            'prediction': prediction
        })

    results = sorted(results, key=lambda x: x['score'], reverse=True)
    return render_template('bulk_result.html', results=results)


# ------------------ Main ------------------ #
if __name__ == '__main__':
    app.run(debug=True)
