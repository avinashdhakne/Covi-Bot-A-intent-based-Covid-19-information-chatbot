<div align="center">

# 🤖 CoviBot: An Intent-Based COVID-19 Information Chatbot

### Reliable COVID-19 answers sourced from the WHO, delivered through a friendly chat interface

*An artificial neural network that understands what you're asking across **571 intents**, trained on **6,849 question patterns** that were scraped from the World Health Organization and expanded with paraphrasing.*

[![Python](https://img.shields.io/badge/Python-3.7%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.7-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![NLTK](https://img.shields.io/badge/NLP-NLTK-154F5B)](https://www.nltk.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Flask](https://img.shields.io/badge/Flask-2.0-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![MySQL](https://img.shields.io/badge/MySQL-Query%20Logging-4479A1?logo=mysql&logoColor=white)](https://www.mysql.com/)
[![Accuracy](https://img.shields.io/badge/Training%20Accuracy-97.75%25-brightgreen)](#-results)

[Why CoviBot](#-why-covibot) •
[Demo](#-example-conversation) •
[How it works](#-how-it-works) •
[Data pipeline](#-data-pipeline) •
[Model](#-the-model) •
[Getting started](#-getting-started) •
[Roadmap](#-roadmap)

</div>

---

## 🌍 Why CoviBot

During the pandemic, people were flooded with **rumours, half-truths and misinformation** about COVID-19. Reliable information existed, but it was buried in long FAQ pages that few people read in full.

**CoviBot turns the WHO's official COVID-19 Q&A into a conversation.** You ask in your own words, the bot works out *what you mean* (your **intent**), and it replies with the matching answer from an authoritative source.

| Who it helps | How |
|---|---|
| 👪 **The general public** | Quick, plain-language answers about symptoms, vaccines, travel and prevention |
| 🏥 **Hospitals and helplines** | Handles repetitive FAQs automatically, so staff can focus on urgent cases |
| 🏛️ **Government and NGOs** | Shares *validated* information at scale, around the clock |
| 🏢 **Organizations** | The same architecture works as an FAQ bot for any domain. Only the dataset needs to change |

## ✨ Features

- **Intent classification with deep learning**: a feed-forward neural network sorts each question into one of 571 intents.
- **Trusted knowledge base**: answers are scraped directly from the [WHO COVID-19 Q&A hub](https://www.who.int/emergencies/diseases/novel-coronavirus-2019/question-and-answers-hub).
- **Paraphrase augmentation**: each question was expanded into many natural rewordings with the T5-based [Parrot](https://github.com/PrithivirajDamodaran/Parrot_Paraphraser) paraphraser, so the bot understands varied phrasing.
- **Small talk**: greetings, thanks, jokes and "what's your name?" make the conversation feel natural.
- **Modern chat UI**: message bubbles with timestamps and asynchronous replies (jQuery AJAX), with no page reloads.
- **Query logging**: every question, the intent it was matched to and the model's confidence are saved to MySQL for analysis and future retraining.
- **Spell-checker prototype**: a TextBlob-based checker with a confidence threshold and a log of unanswered questions (see [notebook 3](Colab_notebooks/3_spelling_Checker.ipynb)).

## 💬 Example conversation

> 🧑 **You:** Hi there
> 🤖 **CoviBot:** Hello, thanks for asking
>
> 🧑 **You:** What is your name?
> 🤖 **CoviBot:** You can call me CoviBot
>
> 🧑 **You:** What is COVID-19?
> 🤖 **CoviBot:** COVID-19 is the disease caused by a new coronavirus called SARS-CoV-2. WHO first learned of this new virus on 31 December 2019, following a report of a cluster of cases of 'viral pneumonia' in Wuhan…
>
> 🧑 **You:** How do I protect myself if I don't know who is infected?
> 🤖 **CoviBot:** Stay safe by taking some simple precautions, such as physical distancing, wearing a mask, especially when distancing cannot be maintained, keeping rooms well ventilated, avoiding crowds and close contact, regularly cleaning your hands…
>
> 🧑 **You:** Thanks
> 🤖 **CoviBot:** Happy to help!

**Topics covered** include what COVID-19 is, symptoms, how it spreads, prevention, masks, vaccines (including for children), variants, Long COVID, travel, shopping and the gym, pets, and much more.

## 🧠 How it works

```mermaid
flowchart LR
    U[🧑 User message] --> A[Clean text<br/>regex]
    A --> B[Tokenize<br/>NLTK]
    B --> C[Remove stopwords]
    C --> D[Porter stemming]
    D --> E[TF-IDF vector<br/>1,764 features]
    E --> F[Neural network<br/>softmax over 571 intents]
    F --> G[Highest-scoring intent]
    G --> H[Pick a response<br/>for that intent]
    H --> R[🤖 Bot reply]
    G -.-> L[(MySQL log<br/>question · tag · confidence)]
```

### System architecture

```mermaid
flowchart TB
    subgraph Browser
        UI[Chat UI<br/>index.html + style.css]
    end

    subgraph Server["Flask server · localhost:8000"]
        R1["GET /<br/>serve chat page"]
        R2["GET /get?msg=…<br/>return bot reply"]
        NLP[NLP pre-processing<br/>NLTK]
        M[Keras model<br/>Ch_model.h5]
        ART[Artifacts<br/>tags.pkl · x_final.pkl<br/>final_data.json]
    end

    DB[(MySQL<br/>vit.Chatbot)]

    UI -- page load --> R1
    UI -- AJAX --> R2
    R2 --> NLP --> M
    ART --> M
    R2 --> DB
    R2 -- response text --> UI
```

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serves the chat interface |
| `/get?msg=<text>` | GET | Classifies the message and returns the bot's reply as plain text |

## 🗂️ Data pipeline

```mermaid
flowchart LR
    A[🌐 WHO Q&A hub<br/>web scraping] -->|515 intents| C[Merge]
    B[✍️ Hand-written<br/>small-talk intents] -->|56 intents| C
    C -->|571 intents| D[Parrot T5 paraphraser<br/>2 augmentation rounds]
    D -->|6,849 patterns| E[final_data.json]
```

| Stage | Tooling | Result |
|---|---|---|
| **1. Scraping** | `requests` + `BeautifulSoup` crawl every WHO FAQ page and pull out each question and answer | 515 intents |
| **2. Merging** | A hand-written set of small-talk and extra COVID intents (greetings, jokes, travel, vaccines for children, Long COVID…) is added | 571 intents |
| **3. Augmentation** | [Parrot](https://github.com/PrithivirajDamodaran/Parrot_Paraphraser) (`prithivida/parrot_paraphraser_on_T5`) generates paraphrases, run twice | **6,849 patterns**, 750 responses |

Each intent in [`final_data.json`](final_data.json) follows the standard intent format:

```json
{
  "tag": "NameQuery",
  "patterns": ["What is your name?", "..."],
  "responses": ["You can call me CoviBot"],
  "context": []
}
```

## 🔬 The model

### Text pre-processing

| Step | Purpose |
|---|---|
| **Regex cleaning** | Strips special characters and punctuation |
| **Word tokenization** (NLTK `punkt`) | Splits a sentence into words |
| **Stopword removal** | Drops low-information words such as *the*, *is* and *a* |
| **Porter stemming** | Reduces words to their root, for example *vaccinated* → *vaccin* |
| **TF-IDF vectorization** | Turns text into weighted numeric features (1,764-term vocabulary) |
| **One-hot labels** | Encodes each intent as a 571-dimensional target vector |

### Neural network architecture

```mermaid
flowchart LR
    I[Input<br/>TF-IDF · 1,764] --> D1[Dense 128<br/>ReLU]
    D1 --> DO1[Dropout 0.3]
    DO1 --> D2[Dense 64<br/>ReLU]
    D2 --> DO2[Dropout 0.3]
    DO2 --> O[Dense 571<br/>Softmax]
```

| Setting | Value |
|---|---|
| Model type | Feed-forward ANN (Keras `Sequential`) |
| Parameters | **271,291** |
| Loss | Categorical cross-entropy |
| Optimizer | SGD with Nesterov momentum (learning rate 0.005, momentum 0.9, decay 1e-6) |
| Epochs / batch size | 500 / 10 |
| Training platform | Google Colab |

## 📈 Results

| Metric | Value |
|---|---:|
| **Training accuracy** | **97.75%** |
| Training loss | ~0.065 |
| Intents | 571 |
| Training patterns | 6,849 |

Dropout of 0.3 after each hidden layer keeps a model with this many classes from simply memorizing the training data, and the paraphrase augmentation gives each intent about 12 example phrasings on average.

> 📄 The full methodology is written up in the [**IEEE-format project paper**](docs/SDP_60_Avinash_Dhakne_IEEE_paper.pdf), with slides in [`docs/SDP_Project_PPT_CSA_60.pptx`](docs/SDP_Project_PPT_CSA_60.pptx).

## 🚀 Getting started

### Prerequisites

| Requirement | Used for |
|---|---|
| Python 3.7–3.9 | TensorFlow 2.7 and the Flask server |
| MySQL Server (or XAMPP) | Logging the chat queries |

### 1️⃣ Clone and install

```bash
git clone https://github.com/avinashdhakne/Covi-Bot-A-intent-based-Covid-19-information-chatbot.git
cd Covi-Bot-A-intent-based-Covid-19-information-chatbot

python -m venv venv
# Windows: venv\Scripts\activate   |   macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
```

> 💡 `requirements.txt` was generated on Windows and includes `pywin32`. On macOS or Linux, remove that line before installing.

### 2️⃣ Download the NLTK data (one time)

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

### 3️⃣ Set up the MySQL log table

```sql
CREATE DATABASE vit;
USE vit;

CREATE TABLE Chatbot (
    id             INT AUTO_INCREMENT PRIMARY KEY,
    Input_question TEXT,
    Tag            VARCHAR(255),
    Probability    VARCHAR(50),
    created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

Then update the MySQL `user` and `password` in the `insert_question()` function in `app.py` to match your local setup.

### 4️⃣ Start the chatbot

```bash
python app.py
```

Open **http://localhost:8000** and start chatting. 🎉

### 🔁 Retrain or customize

Run the Colab notebooks in order:

| # | Notebook | What it does |
|---|---|---|
| 1 | [`1_data_collection_processsing.ipynb`](Colab_notebooks/1_data_collection_processsing.ipynb) | Scrapes the WHO FAQs, merges in custom intents and augments them with Parrot. Outputs `final_data.json` |
| 2 | [`2_model_building.ipynb`](Colab_notebooks/2_model_building.ipynb) | Pre-processes the text, builds the TF-IDF features and trains the network. Outputs `Ch_model.h5`, `vectoriser.pkl`, `tags.pkl` and `x_final.pkl` |
| 3 | [`3_spelling_Checker.ipynb`](Colab_notebooks/3_spelling_Checker.ipynb) | Command-line chat prototype with spell-checking, a confidence threshold and logging of unknown questions |

> 🧩 **Use it for any domain.** Replace `final_data.json` with your own intents (for example, a college FAQ or a product helpdesk), re-run notebook 2, and drop the new artifacts into the project root.

## 📁 Project structure

```text
Covi-Bot/
├── app.py                     # Flask server: NLP pipeline, intent prediction, MySQL logging
├── database_connection.py     # Standalone MySQL insert helper
├── Ch_model.h5                # Trained Keras intent classifier
├── final_data.json            # Knowledge base: 571 intents · 6,849 patterns · 750 responses
├── vectoriser.pkl             # Fitted TF-IDF vectorizer
├── x_final.pkl                # Pre-processed training corpus
├── tags.pkl                   # Ordered list of intent tags (maps model output → intent)
├── requirements.txt
├── templates/
│   └── index.html             # Chat interface (jQuery AJAX)
├── static/styles/
│   └── style.css              # Chat UI styling
├── Colab_notebooks/
│   ├── 1_data_collection_processsing.ipynb
│   ├── 2_model_building.ipynb
│   └── 3_spelling_Checker.ipynb
└── docs/
    ├── SDP_60_Avinash_Dhakne_IEEE_paper.pdf
    └── SDP_Project_PPT_CSA_60.pptx
```

## 🛠️ Tech stack

| Area | Technologies |
|---|---|
| **Deep learning** | TensorFlow 2.7, Keras |
| **NLP** | NLTK (tokenizer, stopwords, Porter stemmer), scikit-learn TF-IDF, TextBlob |
| **Data collection** | Requests, BeautifulSoup, lxml |
| **Data augmentation** | Parrot paraphraser (T5 transformer) |
| **Backend** | Flask |
| **Database** | MySQL (`mysql-connector-python`) |
| **Frontend** | HTML5, CSS3, JavaScript, jQuery, Font Awesome |
| **Tooling** | Google Colab, Jupyter |

## ⚠️ Known limitations

We list these openly so anyone extending the project knows where to start:

- **Static knowledge**: the dataset doesn't update itself. New WHO guidance means re-running the scraper and retraining.
- **No "I don't know" in the web app**: the confidence threshold (0.25) exists only in the notebook prototype, so the web app always answers with its best guess.
- **Training-set accuracy only**: no separate validation or test set was held out, so real-world accuracy on unseen phrasing may be lower.
- **Bag-of-words understanding**: TF-IDF ignores word order and context, so very differently phrased questions can be misclassified.
- **MySQL required**: the app expects a running MySQL server to log queries, and its credentials are hard-coded in `app.py`.
- **Time-sensitive content**: the answers reflect WHO guidance from early 2022 and may be out of date. Always check current official sources.

## 🗺️ Roadmap

- [ ] Add the confidence threshold and a polite fallback reply to the web app
- [ ] Hold out a validation set and report precision, recall and F1 for each intent
- [ ] Try contextual models (LSTM, BERT or sentence transformers) for deeper understanding
- [ ] Try other optimizers (Adam, RMSProp, AdaGrad) and deeper networks
- [ ] Bring the spell-checker into the web UI as "Did you mean…?" suggestions
- [ ] Re-scrape the WHO data on a schedule and retrain automatically
- [ ] Add voice input and output for accessibility
- [ ] Move database credentials to environment variables and make logging optional
- [ ] Containerize with Docker and deploy to the cloud

## 🙏 Acknowledgements

- **Prof. Rajshree Akolkar**, Department of Computer Engineering, [Vishwakarma Institute of Technology, Pune](https://www.vit.edu/), for guidance
- The [World Health Organization](https://www.who.int/) for the publicly available COVID-19 Q&A content
- [Prithiviraj Damodaran](https://github.com/PrithivirajDamodaran/Parrot_Paraphraser) for the Parrot paraphrasing framework
- The [NLTK](https://www.nltk.org/), [scikit-learn](https://scikit-learn.org/), [TensorFlow](https://www.tensorflow.org/) and [Flask](https://flask.palletsprojects.com/) communities

> ⚕️ **Disclaimer:** CoviBot is an educational project and is **not** a substitute for professional medical advice. For health concerns, consult a qualified healthcare provider or your local health authority.

## 👤 Author

**Avinash Dhakne**: Computer Engineering, Vishwakarma Institute of Technology, Pune

[![GitHub](https://img.shields.io/badge/GitHub-avinashdhakne-181717?logo=github)](https://github.com/avinashdhakne)

---

<div align="center">

**Stay informed. Stay safe. 💙**

If you found this project useful or interesting, please consider giving it a ⭐

</div>
