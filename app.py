import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone as PineconeClient, ServerlessSpec
import logging
import threading
import time
import re
import json

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Suppress noisy logs
logging.getLogger("pinecone_plugin_interface").setLevel(logging.WARNING)

# Load environment variables
load_dotenv()
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")

# Initialize Flask app
app = Flask(__name__)

# Global variable for the RAG chain
rag_chain = None
retriever = None
app_initialized = False
init_lock = threading.Lock()

# Primary campus materials
MAIN_CAMPUS_DOC = "campus_overview.pdf"

# System prompt for the AI with citation requirement
system_prompt = (
    "You are a helpful assistant for question-answering tasks about smart campus materials and campus information. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, say that you don't know. "
    "Provide accurate, concise information in a professional manner. "
    "Focus on campus-related topics like facilities, departments, courses, events, policies, and campus services. "
    "At the end of your response, include citations mentioning ONLY the source documents that are actually relevant to your answer. "
    "Format citations as: [Source: filename.pdf, page X]"
    "\n\n"
    "{context}"
)

# Quiz generation prompt
quiz_prompt = (
    "You are an educational assistant tasked with creating quizzes based on academic materials. "
    "Based on the following context from study materials, create a quiz with {num_questions} questions. "
    "For each question, provide:\n"
    "1. The question text\n"
    "2. Four multiple-choice options (A, B, C, D)\n"
    "3. The correct answer (just the letter)\n"
    "4. A brief explanation of why that answer is correct\n\n"
    "Format the quiz as a JSON object with this structure:\n"
    "{{\n"
    "  \"title\": \"Quiz Title\",\n"
    "  \"description\": \"Brief description of quiz content\",\n"
    "  \"questions\": [\n"
    "    {{\n"
    "      \"id\": 1,\n"
    "      \"question\": \"Question text here\",\n"
    "      \"options\": {{\"A\": \"Option A\", \"B\": \"Option B\", \"C\": \"Option C\", \"D\": \"Option D\"}},\n"
    "      \"correct_answer\": \"A\",\n"
    "      \"explanation\": \"Explanation of correct answer\"\n"
    "    }}\n"
    "  ]\n"
    "}}\n\n"
    "Context:\n{context}"
)

# Summarization prompt
summary_prompt = (
    "You are an expert at summarizing academic documents. "
    "Based on the following context from study materials, create a comprehensive summary that includes:\n"
    "1. Main topics and themes covered\n"
    "2. Key concepts and definitions\n"
    "3. Important facts, figures, or dates\n"
    "4. Practical applications or examples mentioned\n"
    "5. Any conclusions or recommendations\n\n"
    "Format the summary in a clear, organized manner with sections and bullet points where appropriate.\n"
    "Keep the summary concise but thorough (approximately 500-800 words).\n\n"
    "Context:\n{context}"
)

def get_embeddings():
    """Get embeddings model with multiple fallback options"""
    try:
        # Try the new langchain-huggingface package
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            logger.info("Using langchain_huggingface.HuggingFaceEmbeddings")
            return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        except ImportError:
            pass
        
        # Try the deprecated import
        try:
            from langchain_community.embeddings import HuggingFaceEmbeddings
            logger.info("Using langchain_community.embeddings.HuggingFaceEmbeddings")
            return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        except ImportError:
            logger.warning("Could not import HuggingFaceEmbeddings")
            return None
            
    except Exception as e:
        logger.error(f"Error getting embeddings: {str(e)}")
        return None

def get_all_documents():
    """Retrieve all documents from Pinecone for summarization/quiz generation"""
    try:
        embeddings = get_embeddings()
        if embeddings is None:
            return []
        
        from langchain_pinecone import Pinecone
        
        # Get vector store
        docsearch = Pinecone.from_existing_index(
            index_name="campus-materials",
            embedding=embeddings
        )
        
        # Retrieve a larger number of documents for comprehensive context
        retriever = docsearch.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 20}  # Get more documents for summarization
        )
        
        # Get diverse documents by using multiple queries
        queries = [
            "campus overview university college",
            "facilities departments courses",
            "students faculty academic programs",
            "technology smart campus sustainability"
        ]
        
        all_docs = []
        for query in queries:
            docs = retriever.invoke(query)
            all_docs.extend(docs)
        
        # Remove duplicates
        seen = set()
        unique_docs = []
        for doc in all_docs:
            doc_id = f"{doc.metadata.get('source', '')}-{doc.metadata.get('page', '')}-{doc.page_content[:100]}"
            if doc_id not in seen:
                seen.add(doc_id)
                unique_docs.append(doc)
        
        return unique_docs[:15]  # Limit to 15 unique documents
    except Exception as e:
        logger.error(f"Error retrieving documents: {str(e)}")
        return []

def generate_summary():
    """Generate a comprehensive summary of all documents"""
    try:
        docs = get_all_documents()
        if not docs:
            return "No documents available for summarization. Please upload documents first."
        
        # Combine context from documents
        context = "\n\n".join([
            f"Source: {doc.metadata.get('source', 'unknown')}, Page: {doc.metadata.get('page', 'unknown')}\nContent: {doc.page_content}"
            for doc in docs
        ])
        
        # Initialize LLM
        from langchain_community.llms import Ollama
        llm = Ollama(model="gemma:2b", temperature=0.3)
        
        # Create prompt template
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system", summary_prompt),
            ("human", "{input}")
        ])
        
        # Format the prompt
        formatted_prompt = prompt.format(context=context, input="Generate a comprehensive summary")
        
        # Get response from LLM
        response = llm.invoke(formatted_prompt)
        
        return response
    except Exception as e:
        logger.error(f"Error generating summary: {str(e)}")
        return f"Error generating summary: {str(e)}"

def generate_quiz(num_questions=5):
    """Generate a quiz based on document content"""
    try:
        docs = get_all_documents()
        if not docs:
            return None
        
        # Combine context from documents
        context = "\n\n".join([
            f"Source: {doc.metadata.get('source', 'unknown')}, Page: {doc.metadata.get('page', 'unknown')}\nContent: {doc.page_content}"
            for doc in docs
        ])
        
        # Initialize LLM
        from langchain_community.llms import Ollama
        llm = Ollama(model="gemma:2b", temperature=0.4)
        
        # Create prompt template
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system", quiz_prompt),
            ("human", "{input}")
        ])
        
        # Format the prompt
        formatted_prompt = prompt.format(
            context=context, 
            num_questions=num_questions,
            input="Generate a quiz based on the study materials"
        )
        
        # Get response from LLM
        response = llm.invoke(formatted_prompt)
        
        # Try to parse JSON from response
        try:
            # Extract JSON from response if it contains other text
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                quiz_json = json.loads(json_match.group())
                return quiz_json
            else:
                # If no JSON found, create a structured quiz from the text
                return {
                    "title": "Study Materials Quiz",
                    "description": "Quiz generated from uploaded documents",
                    "questions": parse_quiz_from_text(response)
                }
        except json.JSONDecodeError:
            # If JSON parsing fails, return the raw response
            return {
                "title": "Study Materials Quiz",
                "description": "Quiz generated from uploaded documents",
                "raw_response": response
            }
    except Exception as e:
        logger.error(f"Error generating quiz: {str(e)}")
        return None

def parse_quiz_from_text(text):
    """Parse quiz questions from text response"""
    questions = []
    question_blocks = re.split(r'\n\d+\.|\nQuestion\s*\d+:', text)
    
    for i, block in enumerate(question_blocks[1:6], 1):  # Limit to 5 questions
        lines = [line.strip() for line in block.strip().split('\n') if line.strip()]
        if len(lines) >= 6:
            question_text = lines[0]
            options = {}
            correct_answer = None
            explanation = ""
            
            for line in lines[1:]:
                if re.match(r'^[A-D]\.', line):
                    option_match = re.match(r'^([A-D])\.\s*(.*)$', line)
                    if option_match:
                        options[option_match.group(1)] = option_match.group(2)
                elif re.match(r'^Correct.*[A-D]', line, re.IGNORECASE):
                    match = re.search(r'([A-D])', line)
                    if match:
                        correct_answer = match.group(1)
                elif 'explanation' in line.lower() or 'because' in line.lower():
                    explanation = line
            
            if question_text and len(options) == 4 and correct_answer:
                questions.append({
                    "id": i,
                    "question": question_text,
                    "options": options,
                    "correct_answer": correct_answer,
                    "explanation": explanation if explanation else "No explanation provided"
                })
    
    return questions if questions else [{"id": 1, "question": "Could not parse quiz questions from response", "options": {"A": "Option A", "B": "Option B", "C": "Option C", "D": "Option D"}, "correct_answer": "A", "explanation": "Please try again or check the uploaded documents."}]

def initialize_pinecone_index():
    """Initialize Pinecone index if it doesn't exist"""
    try:
        pc = PineconeClient(api_key=PINECONE_API_KEY)
        index_name = "campus-materials"
        
        # Check if index exists, create if not
        if index_name not in pc.list_indexes().names():
            logger.info(f"Creating Pinecone index: {index_name}")
            pc.create_index(
                name=index_name,
                dimension=384,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            time.sleep(10)
            return True, pc
        logger.info(f"Pinecone index {index_name} already exists")
        return False, pc
    except Exception as e:
        logger.error(f"Error initializing Pinecone: {str(e)}")
        return False, None

def load_and_process_pdfs(pc):
    """Load and process PDF documents"""
    pdf_folder = "research/Data/"
    all_documents = []
    
    if not os.path.exists(pdf_folder):
        logger.error(f"PDF folder not found: {pdf_folder}")
        return False
    
    for file_name in os.listdir(pdf_folder):
        if file_name.endswith(".pdf"):
            pdf_path = os.path.join(pdf_folder, file_name)
            logger.info(f"Loading PDF: {pdf_path}")
            try:
                loader = PyPDFLoader(pdf_path)
                docs = loader.load()
                
                for doc in docs:
                    doc.metadata["source"] = file_name
                    if "page" not in doc.metadata:
                        doc.metadata["page"] = "unknown"
                
                all_documents.extend(docs)
                logger.info(f"Loaded {len(docs)} pages from {file_name}")
            except Exception as e:
                logger.error(f"Error loading {pdf_path}: {str(e)}")
    
    if not all_documents:
        logger.error("No documents were loaded")
        return False
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=400,
        separators=["\n\n", "\n", " ", ""],
        length_function=len
    )
    text_chunks = splitter.split_documents(all_documents)
    logger.info(f"Split into {len(text_chunks)} text chunks")
    
    embeddings = get_embeddings()
    if embeddings is None:
        logger.error("No embedding method available.")
        return False
    
    logger.info("Uploading documents to Pinecone...")
    try:
        from langchain_pinecone import Pinecone
        
        batch_size = 50
        for i in range(0, len(text_chunks), batch_size):
            batch = text_chunks[i:i+batch_size]
            batch_num = i//batch_size + 1
            total_batches = (len(text_chunks)-1)//batch_size + 1
            logger.info(f"Processing batch {batch_num}/{total_batches}")
            
            Pinecone.from_documents(
                documents=batch,
                embedding=embeddings,
                index_name="campus-materials"
            )
            
            time.sleep(2)
            
        logger.info("Documents uploaded to Pinecone successfully")
        return True
    except Exception as e:
        logger.error(f"Error uploading to Pinecone: {str(e)}")
        return False

def expand_query(query):
    """Add related terms to improve retrieval"""
    query_expansions = {
        "campus": "university college school institution education academic",
        "smart": "intelligent digital technology iot connected automated",
        "facility": "building infrastructure resource amenity equipment",
        "department": "division faculty school program administration",
        "course": "class subject curriculum lecture seminar tutorial",
        "student": "undergraduate graduate pupil learner scholar",
        "faculty": "professor instructor teacher academic staff",
        "library": "books resources study research reference",
        "lab": "laboratory experiment research science technology",
        "technology": "tech digital computer software hardware",
        "sustainability": "green eco-friendly environment energy conservation",
        "iot": "internet of things sensors devices connected smart",
        "transportation": "transit shuttle bus parking mobility",
        "security": "safety protection surveillance access control",
        "admission": "enrollment application acceptance requirements",
        "tuition": "fees cost payment financial aid scholarship",
        "housing": "dormitory residence hall accommodation living",
        "event": "activity program conference seminar workshop",
        "research": "study investigation experiment analysis project"
    }
    
    expanded = query.lower()
    for term, expansion in query_expansions.items():
        if term in expanded:
            expanded += " " + expansion
    
    return expanded

def setup_rag_chain():
    """Set up the RAG chain for question answering"""
    try:
        embeddings = get_embeddings()
        if embeddings is None:
            logger.error("No embeddings available.")
            return None, None
        
        from langchain_pinecone import Pinecone
        
        docsearch = Pinecone.from_existing_index(
            index_name="campus-materials",
            embedding=embeddings
        )
        
        retriever = docsearch.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": 1
            }
        )
        
        from langchain_community.llms import Ollama
        llm = Ollama(model="gemma:2b", temperature=0.4)
        
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}")
        ])
        
        def simple_rag_chain(query_dict):
            question = query_dict["input"]
            docs = retriever.invoke(question)
            
            context = "\n\n".join([
                f"Source: {doc.metadata.get('source', 'unknown')}, Page: {doc.metadata.get('page', 'unknown')}\nContent: {doc.page_content}"
                for doc in docs
            ])
            
            formatted_prompt = prompt.format(context=context, input=question)
            response = llm.invoke(formatted_prompt)
            
            return {
                "answer": response,
                "context": docs
            }
        
        return simple_rag_chain, retriever
    except Exception as e:
        logger.error(f"Error setting up RAG chain: {str(e)}")
        return None, None

def initialize_app():
    """Initialize the application"""
    global rag_chain, app_initialized, retriever
    
    with init_lock:
        if app_initialized:
            return
            
        logger.info("Initializing application...")
        
        index_created, pc = initialize_pinecone_index()
        
        if pc is None:
            logger.error("Failed to initialize Pinecone")
            app_initialized = True
            return
            
        if index_created:
            logger.info("Processing PDF documents...")
            success = load_and_process_pdfs(pc)
            if not success:
                logger.error("Failed to process PDF documents")
        
        rag_chain, retriever = setup_rag_chain()
        if rag_chain is None:
            logger.error("Failed to set up RAG chain")
        else:
            logger.info("RAG chain setup completed successfully")
        
        app_initialized = True

@app.before_request
def before_request():
    """Initialize the app before the first request"""
    if not app_initialized:
        thread = threading.Thread(target=initialize_app)
        thread.daemon = True
        thread.start()

@app.route("/")
def home():
    """Render the main chat interface"""
    return render_template("chat.html")

@app.route("/quiz")
def quiz_page():
    """Render the quiz interface"""
    return render_template("quiz.html")

@app.route("/summarize_doc")
def summarize_page():
    """Render the summarization interface"""
    return render_template("summarize.html")

@app.route("/status")
def status():
    """Check application status"""
    return jsonify({
        "initialized": app_initialized,
        "rag_chain_ready": rag_chain is not None
    })

@app.route("/ask", methods=["POST"])
def ask_question():
    """Handle question asking with accurate citations"""
    if not app_initialized:
        return jsonify({"answer": "System is still initializing. Please try again in a moment."})
    
    if rag_chain is None:
        return jsonify({"answer": "RAG system not available."})
    
    try:
        data = request.get_json()
        question = data.get("question", "")
        
        if not question:
            return jsonify({"answer": "Please provide a question."})
        
        expanded_question = expand_query(question)
        logger.info(f"Original question: '{question}', Expanded: '{expanded_question}'")
        
        response = rag_chain({"input": expanded_question})
        answer = response["answer"]
        
        retrieved_docs = response.get("context", [])
        sources = set()
        
        if retrieved_docs:
            for doc in retrieved_docs:
                source = doc.metadata.get("source", "unknown")
                page = doc.metadata.get("page", "unknown")
                sources.add(f"[Source: {source}, page {page}]")
        
        if sources:
            answer += f"\n\n**Citations:**\n" + "\n".join(sorted(sources))
        else:
            answer += f"\n\n*No specific sources identified for this information*"
        
        return jsonify({"answer": answer})
    except Exception as e:
        logger.error(f"Error processing question: {str(e)}")
        return jsonify({"answer": "Sorry, I encountered an error while processing your question."})

@app.route("/summarize", methods=["POST"])
def summarize():
    """Generate summary of all documents"""
    if not app_initialized:
        return jsonify({"summary": "System is still initializing. Please try again in a moment."})
    
    try:
        summary = generate_summary()
        return jsonify({"summary": summary})
    except Exception as e:
        logger.error(f"Error generating summary: {str(e)}")
        return jsonify({"summary": f"Error generating summary: {str(e)}"})

@app.route("/generate_quiz", methods=["POST"])
def generate_quiz_endpoint():
    """Generate quiz based on documents"""
    if not app_initialized:
        return jsonify({"error": "System is still initializing. Please try again in a moment."})
    
    try:
        data = request.get_json()
        num_questions = data.get("num_questions", 5)
        difficulty = data.get("difficulty", "mixed")  # Add this line
        
        quiz = generate_quiz(num_questions)
        if quiz:
            return jsonify(quiz)
        else:
            return jsonify({"error": "Failed to generate quiz. No documents available."})
    except Exception as e:
        logger.error(f"Error generating quiz: {str(e)}")
        return jsonify({"error": f"Error generating quiz: {str(e)}"})
    
@app.route("/quiz", methods=["POST"])
def quiz():
    """Generate quiz for chat interface (simple version)"""
    if not app_initialized:
        return jsonify({"quiz": "System is still initializing. Please try again in a moment."})
    
    try:
        quiz_data = generate_quiz(5)
        if quiz_data:
            # Format quiz for chat display
            quiz_text = f"**{quiz_data.get('title', 'Quiz')}**\n\n"
            quiz_text += f"{quiz_data.get('description', 'Based on uploaded documents')}\n\n"
            
            if quiz_data.get('questions'):
                for i, q in enumerate(quiz_data['questions'][:3]):  # Show only 3 questions in chat
                    quiz_text += f"{i+1}. {q.get('question', '')}\n"
                    if q.get('options'):
                        for letter, text in q['options'].items():
                            quiz_text += f"   {letter}. {text}\n"
                    quiz_text += "\n"
                
                quiz_text += "*For a full interactive quiz with more questions, use the 'Generate Quiz' button.*"
            else:
                quiz_text = quiz_data.get('raw_response', 'No quiz generated.')
            
            return jsonify({"quiz": quiz_text})
        else:
            return jsonify({"quiz": "No documents available to generate quiz. Please upload documents first."})
    except Exception as e:
        logger.error(f"Error generating quiz for chat: {str(e)}")
        return jsonify({"quiz": f"Error generating quiz: {str(e)}"})
@app.route("/upload", methods=["POST"])
def upload_pdf():
    """Handle PDF uploads"""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        if file and file.filename.endswith('.pdf'):
            upload_folder = "uploads"
            os.makedirs(upload_folder, exist_ok=True)
            file_path = os.path.join(upload_folder, file.filename)
            file.save(file_path)
            
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            
            for doc in docs:
                doc.metadata["source"] = file.filename
                if "page" not in doc.metadata:
                    doc.metadata["page"] = "unknown"
            
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=400,
                separators=["\n\n", "\n", " ", ""],
                length_function=len
            )
            text_chunks = splitter.split_documents(docs)
            
            embeddings = get_embeddings()
            if embeddings is None:
                return jsonify({"error": "Embeddings not available."}), 500
            
            from langchain_pinecone import Pinecone
            
            batch_size = 50
            for i in range(0, len(text_chunks), batch_size):
                batch = text_chunks[i:i+batch_size]
                Pinecone.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    index_name="campus-materials"
                )
                time.sleep(1)
            
            return jsonify({"message": f"PDF '{file.filename}' uploaded and processed successfully", "filename": file.filename})
        else:
            return jsonify({"error": "Invalid file type. Please upload a PDF."}), 400
    except Exception as e:
        logger.error(f"Error uploading PDF: {str(e)}")
        return jsonify({"error": "Failed to process PDF"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
