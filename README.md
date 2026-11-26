# DocAI — AI-Powered Documentation Assistant & Quiz Generator

DocAI is an intelligent documentation learning platform that combines
Retrieval-Augmented Generation (RAG) with dynamic AI-powered assessments.

The application automatically crawls technical documentation, processes
and indexes its content, and enables users to interact with it through
a conversational assistant and personalized quizzes.

## Key Features

### Documentation Assistant

- Automated documentation crawling from website URLs.
- Intelligent crawler selection and fallback mechanisms.
- HTML cleaning and Markdown conversion.
- Semantic text chunking and metadata generation.
- Persistent vector database storage.
- Hybrid retrieval using semantic search and BM25.
- Cross-encoder reranking.
- Multi-hop retrieval.
- Conversational question answering.
- Documentation-grounded responses with source references.

### Dynamic Quiz Generator

- Automatic MCQ generation from ingested documentation.
- Knowledge base and library selection.
- Optional topic-specific quiz generation.
- Easy, Medium and Hard difficulty levels.
- Configurable question count.
- Four answer options per question.
- Structured JSON generation and validation.
- Interactive answer selection.
- Automatic scoring and performance evaluation.
- Correct answer explanations.
- Original documentation references.
- Quiz retake and regeneration functionality.

## System Architecture

```mermaid
flowchart TD
    A[Documentation URL] --> B[Intelligent Web Crawler]
    B --> C[Content Extraction]
    C --> D[Markdown and Metadata]
    D --> E[Text Preprocessing and Chunking]
    E --> F[Embedding Generation]
    F --> G[(ChromaDB Vector Database)]

    G --> H[Hybrid Retrieval]
    H --> I[BM25 and Semantic Search]
    I --> J[Cross-Encoder Reranking]
    J --> K[Context and Token Budget Controller]

    K --> L[Documentation Assistant]
    K --> M[Dynamic Quiz Generator]

    L --> N[Groq LLM]
    M --> N

    N --> O[Grounded Answers and Citations]
    N --> P[Structured Quiz JSON]

    P --> Q[Quiz Validation]
    Q --> R[Interactive MCQs]
    R --> S[Scoring and Evaluation]

    O --> T[Streamlit Interface]
    S --> T
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| User Interface | Streamlit |
| LLM Provider | Groq |
| Language Model | openai/gpt-oss-20b |
| AI Framework | LangChain |
| Workflow Orchestration | LangGraph |
| Vector Database | ChromaDB / FAISS |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Embedding Framework | SentenceTransformers |
| Sparse Retrieval | BM25 |
| Dense Retrieval | Semantic Vector Search |
| Reranking | MS MARCO MiniLM Cross-Encoder |
| Web Crawling | Trafilatura, BeautifulSoup, Crawl4AI, Firecrawl |
| Browser Automation | Playwright |
| Data Validation | Pydantic |
| Configuration | Python-dotenv |
| Version Control | Git and GitHub |

## Documentation Processing Pipeline

1. The user provides a documentation URL.
2. The crawler selects an appropriate extraction backend.
3. Website content is fetched and converted into Markdown.
4. Unnecessary HTML elements and duplicate content are removed.
5. Documentation is divided into meaningful text chunks.
6. Metadata and source URLs are associated with each chunk.
7. SentenceTransformers generates vector embeddings.
8. Embeddings are stored in the persistent vector database.
9. Relevant chunks are retrieved when the user submits a query.
10. The LLM generates a documentation-grounded response.

## Quiz Generation Workflow

```mermaid
flowchart TD
    A[Select Knowledge Base] --> B[Select Topic]
    B --> C[Difficulty and Question Count]
    C --> D[Retrieve Relevant Documentation]
    D --> E[Context Selection]
    E --> F[Token Budget Management]
    F --> G[Groq Quiz Generation]
    G --> H[Structured JSON Validation]
    H --> I[Display Interactive Questions]
    I --> J[User Submits Answers]
    J --> K[Local Score Calculation]
    K --> L[Results and Explanations]
    L --> M[Documentation References]
```

The quiz generation engine uses the existing knowledge base to create
multiple-choice questions without requiring additional website crawling.

Generated questions are validated before being displayed. Quiz evaluation
is performed locally, avoiding unnecessary LLM API requests.

## Token Optimization and API Management

The application includes optimizations designed to reduce unnecessary
API consumption and prevent oversized requests.

- Configurable context token budgets.
- Final Top-K retrieval enforcement.
- Duplicate chunk removal.
- Relevance-based context selection.
- Bounded conversation history.
- Configurable completion token limits.
- Single-pass RAG response generation.
- Batched quiz generation.
- Tokens-per-minute pacing.
- Graceful handling of API rate-limit errors.

These optimizations improve resource utilization while preserving
documentation-grounded generation.

## Project Structure

```text
7thSem_MinorProject/
|
|-- config/
|   |-- settings.py
|   |-- logging_config.py
|
|-- crawler/
|   |-- backends/
|   |-- spider.py
|   |-- router.py
|   |-- filters.py
|   |-- validator.py
|   |-- extractor.py
|
|-- preprocessing/
|   |-- cleaner.py
|   |-- chunker.py
|   |-- metadata.py
|
|-- embeddings/
|   |-- embedder.py
|
|-- vectordb/
|   |-- vector_store.py
|
|-- retrieval/
|   |-- searcher.py
|   |-- hybrid_retriever.py
|
|-- pipeline/
|   |-- rag_chain.py
|   |-- quiz_chain.py
|
|-- prompts/
|   |-- templates.py
|   |-- quiz_templates.py
|
|-- ui/
|   |-- app.py
|   |-- quiz.py
|
|-- utils/
|   |-- helpers.py
|
|-- tests/
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- README.md
```

The knowledge base, vector database storage and logs are generated
locally and excluded from Git version control.

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Internet connection
- Groq API key

### 1. Clone the Repository

```powershell
git clone https://github.com/RuchaParmar156/7thSem_MinorProject.git
cd 7thSem_MinorProject
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 3. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Install Playwright Chromium

```powershell
python -m playwright install chromium
```

### 6. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Open the `.env` file and configure the following values:

```env
GROQ_API_KEY=your_groq_api_key
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-20b
LLM_TEMPERATURE=0.0

CRAWLER_TYPE=trafilatura
FIRECRAWL_API_KEY=

CRAWL_ALLOWED_DOMAINS=[]
CRAWL_ALLOWED_PREFIXES=[]

EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
VECTOR_DB_TYPE=chroma
```

Generate your Groq API key at:

https://console.groq.com/keys

Firecrawl is optional. Local crawling backends do not require
a separate crawling API key.

Never commit the `.env` file or expose API credentials.

### 7. Run the Application

```powershell
python -m streamlit run ui/app.py
```

Open the application in your browser:

http://localhost:8501

## How to Use

### Documentation Assistant

1. Launch the application.
2. Open Crawl & Index New Documentation.
3. Enter a technical documentation URL.
4. Complete the ingestion process.
5. Select the desired knowledge base.
6. Ask questions about the ingested documentation.
7. View the generated answer and its source references.

Example documentation sources:

- https://docs.python.org/3/tutorial/
- https://www.w3schools.com/python/python_intro.asp

### Quiz Generator

1. Select Quiz Generator from the sidebar.
2. Choose an ingested knowledge base.
3. Enter an optional quiz topic.
4. Select the difficulty level.
5. Select the number of questions.
6. Click Generate Quiz.
7. Answer the generated questions.
8. Submit the quiz.
9. Review your score, correct answers, explanations and sources.

## Application Screenshots

### Documentation Assistant

![Documentation Assistant](screenshots/documentation-assistant.png)

### Dynamic Quiz Generator

![Quiz Generator](screenshots/quiz-generator.png)

### Quiz Results and Evaluation

![Quiz Results](screenshots/quiz-results.png)

## Testing

Run the RAG budgeting regression tests:

```powershell
python -m unittest discover -s tests -p "test_rag_budgeting.py" -v
```

Run all discoverable unit tests:

```powershell
python -m unittest discover -s tests -v
```

Testing covers areas such as:

- Retrieval deduplication.
- Top-K enforcement.
- Context token budgeting.
- Conversation history management.
- API error handling.
- Quiz generation and evaluation.

## Security and Resource Management

- API credentials are stored in environment variables.
- Sensitive and generated files are excluded from Git.
- Local embedding generation reduces external API dependency.
- Quiz scoring is performed locally.
- Crawled documentation is treated as reference data.
- API requests are managed through configurable token budgets.

## Known Limitations

- Answer accuracy depends on documentation quality and retrieval relevance.
- Some websites may restrict automated crawling.
- Large quizzes may require multiple generation batches.
- API rate limits may increase quiz generation time.
- AI-generated questions and explanations may require verification.
- Initial model loading and indexing may consume significant system resources.

## Future Enhancements

- Adaptive quizzes based on user performance.
- Personalized learning recommendations.
- Quiz history and progress tracking.
- Exportable assessment reports.
- Flashcard generation.
- Multilingual documentation support.
- PDF and document upload support.
- Improved retrieval evaluation.
- User authentication.
- Cloud deployment.

## Academic Project

**Project:** 7th Semester Minor Project

**Domain:** Artificial Intelligence, Generative AI,
Retrieval-Augmented Generation and Educational Technology.

**Project Name:** DocAI — AI-Powered Documentation
Assistant and Dynamic Quiz Generator.

---

Transforming technical documentation into interactive
learning and intelligent assessments.
