
from flask import Flask, render_template, request, redirect, url_for, session
import speech_recognition as sr
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Replace with a secret key for session management
# Example ground truth for testing purposes (replace with actual data for real use)
ground_truth_texts = {
    "en": ["hello", "good morning", "how are you"],
    "hi": ["नमस्ते", "सुप्रभात", "आप कैसे हैं"],
    "te": ["హలో", "శుభోదయం", "మీరు ఎలా ఉన్నారు"],
    "ta": ["வணக்கம்", "காலை வணக்கம்", "நீங்கள் எப்படி இருக்கிறீர்கள்"],
    "kn": ["ಹಲೋ", "ಶುಭೋದಯ", "ನೀವು ಹೇಗಿದ್ದೀರಿ"]
}


@app.route('/')
def welcome():
    return render_template('welcome.html')

# Mock CNN model (replace this with your actual model)
def create_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim=10000, output_dim=16, input_length=100),
        tf.keras.layers.Conv1D(128, 5, activation='relu'),
        tf.keras.layers.GlobalMaxPooling1D(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# Mock login check (replace this with your actual authentication logic)
users = {'admin': 'admin'}

# Initialize CNN model
text_model = create_model()
tokenizer = Tokenizer()

def recognize_speech(language='en-IN'):
    r = sr.Recognizer()

    with sr.Microphone() as source:
        print('Say Something:')
        audio = r.listen(source)
        print('Done!')

    try:
        text = r.recognize_google(audio, language=language)
        return text

    except sr.UnknownValueError:
        return 'Google Web Speech API could not understand the audio.'
    except sr.RequestError as e:
        return f'Could not request results from Google Web Speech API; {e}'
    except Exception as e:
        return f'An error occurred: {e}'

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        if username in users and users[username] == password:
            session['username'] = username  # Set the session variable
            return redirect(url_for('index'))
        else:
            return "Login failed. Please check your username and password."

    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        if username not in users:
            users[username] = password
            return redirect(url_for('login'))
        else:
            return "Registration failed. User already exists."

    return render_template('register.html')



@app.route('/index', methods=['GET', 'POST'])
def index():
    if 'username' in session:  # Check if the user is logged in
        if request.method == 'POST':
            selected_language = request.form['language']
            print(f"Selected Language: {selected_language}")  # Debug

            recognized_text = recognize_speech(language=f'{selected_language.lower()}-IN')
            print(f"Recognized Text: {recognized_text}")  # Debug

            # Perform text classification using the CNN model
            sequences = tokenizer.texts_to_sequences([recognized_text])
            padded = pad_sequences(sequences, maxlen=100)
            result = text_model.predict(padded)
            print(f"Model Prediction: {result}")  # Debug

            # Ground truth simulation
            actual_texts = ground_truth_texts.get(selected_language.lower(), [""])
            if not actual_texts or recognized_text is None:
                mse = "N/A (No ground truth available)"
                print("MSE Calculation skipped due to missing ground truth or recognized text.")  # Debug
            else:
                true_text = np.random.choice(actual_texts)  # Simulate ground truth
                mse = np.mean([(len(true_text) - len(recognized_text)) ** 2])
                print(f"True Text: {true_text}, MSE: {mse}")  # Debug

            return render_template(
                'index.html',
                text=recognized_text,
                language=selected_language,
                result=result[0][0],
                mse=mse
            )

        return render_template('index.html', text=None, language=None)

    # If not logged in, redirect to the login page
    return redirect(url_for('login'))


if __name__ == '__main__':
    app.run(port=5003)