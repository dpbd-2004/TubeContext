import os
import streamlit as st
from dotenv import load_dotenv
from urllib.parse import urlparse, parse_qs

# --- Core LangChain Imports ---
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# --- HuggingFace Imports ---
from langchain_huggingface import (
    HuggingFaceEndpoint,
    ChatHuggingFace,
)
from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings


# --- Other Libs ---
# Import the specific error classes we want to catch
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound

# --- Load Environment Variables ---
# Load the .env file (should contain HUGGINGFACEHUB_API_TOKEN)
load_dotenv()

# Check if the token is loaded
if "HUGGINGFACEHUB_API_TOKEN" not in os.environ:
    st.error(
        "HUGGINGFACEHUB_API_TOKEN not found in .env file. Please create a .env file and add it."
    )
    st.stop()

HF_TOKEN = os.environ["HUGGINGFACEHUB_API_TOKEN"]

# ==================================================================================
#                          CUSTOM STYLING (The "Out of this World" part)
# ==================================================================================

st.markdown(
    """
<style>
    /* Main app background */
    .stApp {
        background: #0f0c29;  /* fallback for old browsers */
        background: -webkit-linear-gradient(to right, #24243e, #302b63, #0f0c29);  /* Chrome 10-25, Safari 5.1-6 */
        background: linear-gradient(to right, #24243e, #302b63, #0f0c29); /* W3C, IE 10+/ Edge, Firefox 16+, Chrome 26+, Opera 12+, Safari 7+ */
    }
    /* ... (rest of the CSS is the same) ... */
    [data-testid="stSidebar"] { background-color: rgba(30, 30, 60, 0.8); backdrop-filter: blur(5px); }
    [data-testid="stSidebar"] h2 { color: #00BFFF; }
    [data-testid="stAppViewContainer"] > .main { background-color: transparent; }
    [data-testid="stChatInput"] { background-color: rgba(40, 40, 70, 0.8); border-top: 1px solid #00BFFF; border-radius: 10px; backdrop-filter: blur(5px); }
    [data-testid="stTextInput"] > div > div > input { color: white; background-color: transparent; }
    [data-testid="chatAvatarIcon-user"] { background-color: #7F00FF; }
    [data-testid="chatAvatarIcon-assistant"] { background-color: #00BFFF; }
    .stButton > button { background-color: #7F00FF; color: white; border: 1px solid #7F00FF; border-radius: 5px; transition: all 0.3s ease; }
    .stButton > button:hover { background-color: transparent; color: #00BFFF; border: 1px solid #00BFFF; box-shadow: 0 0 10px #00BFFF; }
    .stButton > button:active { background-color: #00BFFF; color: black; }
    h1 { color: #FFFFFF; text-shadow: 0 0 15px #00BFFF, 0 0 25px #00BFFF; }
</style>
""",
    unsafe_allow_html=True,
)


# ==================================================================================
#                          HELPER FUNCTIONS (with Caching)
# ==================================================================================


def get_video_id(url):
    """Extracts the YouTube video ID from a URL."""
    video_id = None
    if "youtu.be" in url:
        video_id = url.split("/")[-1]
    if "youtube.com" in url:
        parsed_url = urlparse(url)
        video_id = parse_qs(parsed_url.query).get("v", [None])[0]
    
    # This will print to your VSCode terminal
    print(f"--- Extracted Video ID: {video_id} ---")
    return video_id


@st.cache_data(show_spinner="Fetching transcript...")
def get_transcript(video_id):
    """Fetches and flattens the transcript."""
    try:
        # --- THIS IS THE NEW LOGIC (v7) ---
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        
        # This print will show up in your VSCode terminal
        print(f"--- Available Transcripts for {video_id} ---")
        print(list(transcript_list))
        print("-----------------------------------------")

        transcript_obj = None
        
        # 1. Try to find a MANUAL English transcript
        for t in transcript_list:
            if not t.is_generated and t.language_code.startswith('en'):
                print("--- Found MANUAL English transcript ---")
                transcript_obj = t
                break

        # 2. If no manual one, try to find a GENERATED English transcript
        if not transcript_obj:
            for t in transcript_list:
                if t.is_generated and t.language_code.startswith('en'):
                    print("--- Found AUTO-GENERATED English transcript ---")
                    transcript_obj = t
                    break
        
        # 3. If still nothing, then fail
        if not transcript_obj:
            st.error(f"No English transcripts (manual or auto-generated) could be found for video {video_id}.")
            return None

        transcript_chunks = transcript_obj.fetch()
        transcript = " ".join(chunk["text"] for chunk in transcript_chunks)
        return transcript
        # --- END OF NEW LOGIC ---
        
    except TranscriptsDisabled:
        st.error("Transcripts are completely disabled for this video (or it's a live stream).")
        return None
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
        return None


@st.cache_resource(show_spinner="Building knowledge base...")
def create_vector_store(_transcript):
    """Creates the FAISS vector store from the transcript."""
    if not _transcript:
        return None

    # 1. Split the text
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([_transcript])

    # 2. Create embeddings (Using the free HuggingFace model)
    embeddings = HuggingFaceInferenceAPIEmbeddings(
        api_key=HF_TOKEN, model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # 3. Create FAISS vector store
    try:
        vector_store = FAISS.from_documents(chunks, embeddings)
        return vector_store
    except Exception as e:
        st.error(f"Error creating vector store: {e}")
        return None


@st.cache_resource
def get_rag_chain(vector_store):
    """Creates the RAG chain using the user-specified Mistral model."""

    # 1. Create the Retriever
    retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": 4}
    )

    # 2. Create the LLM (using your provided snippet)
    llm_endpoint = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.2",
        task="text-generation",
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        repetition_penalty=1.1,
    )
    # --- TYPO FIX HERE ---
    llm = ChatHuggingFace(llm=llm_endpoint)

    # 3. Create the Prompt Template (Optimized for Mistral)
    prompt_template = """
    <s>[INST] You are a helpful assistant.
    Answer ONLY from the provided transcript context.
    If the context is insufficient, just say you don't know.
    Do not make up answers.

    CONTEXT:
    {context}

    QUESTION:
    {question} [/INST]
    """
    prompt = PromptTemplate.from_template(prompt_template)

    # 4. Helper function to format docs
    def format_docs(retrieved_docs):
        return "\n\n".join(doc.page_content for doc in retrieved_docs)

    # 5. Build the RAG chain (using the same LCEL structure as your notebook)
    rag_chain = (
        RunnableParallel(
            {
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough(),
            }
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


# ==================================================================================
#                                  STREAMLIT UI
# ==================================================================================

st.title("🚀 Mech-Mind RAG")
st.sidebar.header("Video Processing")

# Initialize session state variables
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

# --- Sidebar for URL input ---
youtube_url = st.sidebar.text_input("Enter YouTube URL:", key="youtube_url_input")

if st.sidebar.button("Process Video", key="process_button"):
    if youtube_url:
        video_id = get_video_id(youtube_url)
        if video_id:
            with st.sidebar:
                st.session_state.video_id = video_id
                
                # 1. Get Transcript
                transcript = get_transcript(video_id)
                
                if transcript:
                    # 2. Create Vector Store
                    vector_store = create_vector_store(transcript)
                    
                    if vector_store:
                        # 3. Create RAG Chain
                        st.session_state.rag_chain = get_rag_chain(vector_store)
                        st.success("Video processed! You can now ask questions.")
                        # Clear chat history for the new video
                        st.session_state.messages = []
                    else:
                        st.error("Failed to create the knowledge base.")
                else:
                    st.error("Failed to get the video transcript.")
        else:
            st.sidebar.error("Invalid YouTube URL.")
    else:
        st.sidebar.warning("Please enter a YouTube URL.")


# --- Main Chat Interface ---
if st.session_state.rag_chain:
    st.info("Chat with the video transcript. The AI will only use the video's content to answer.")

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle new chat input
    if prompt := st.chat_input("Ask a question about the video..."):
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Stream the response
                    response_stream = st.session_state.rag_chain.stream(prompt)
                    response = st.write_stream(response_stream)
                    
                    # Add full response to history
                    st.session_state.messages.append(
                        {"role": "assistant", "content": response}
                    )
                except Exception as e:
                    st.error(f"An error occurred while generating the response: {e}")
                    # Add error to history
                    error_message = f"Sorry, I encountered an error: {e}"
                    st.session_state.messages.append(
                        {"role": "assistant", "content": error_message}
                    )
                    st.markdown(error_message)
else:
    st.info("Please enter a YouTube URL in the sidebar and click 'Process Video' to begin.")