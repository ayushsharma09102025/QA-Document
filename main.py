import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain_community.vectorstores import Pinecone
from pinecone import Pinecone as PineconeClient
from langchain_classic.chains import ConversationalRetrievalChain


# Load environment variables
load_dotenv()

# Azure credentials
AZURE_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
AZURE_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")

# Pinecone credentials
PINECONE_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = "doc-qa-index"

# Initialize Pinecone
pinecone_client = PineconeClient(api_key=PINECONE_KEY)

# Create Pinecone index if not exists
if INDEX_NAME not in [i["name"] for i in pinecone_client.list_indexes()]:
    pinecone_client.create_index(name=INDEX_NAME, dimension=1026, metric="cosine")

# Load and process PDF
loader = PyPDFLoader("C:/Users/HP/Documents/Document_Q&A_System/sample1.pdf")
documents = loader.load()

# Split text into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
document_chunks = splitter.split_documents(documents)

# Create embeddings using Azure OpenAI
embeddings_model = AzureOpenAIEmbeddings(
    model="text-embedding-3-small",
    azure_endpoint=AZURE_ENDPOINT,
    api_key=AZURE_KEY
)

# Store embeddings in Pinecone
vector_store = Pinecone.from_documents(document_chunks, embeddings_model, index_name=INDEX_NAME)

# Create GPT-4o model with Azure
chat_model = AzureChatOpenAI(
    azure_endpoint=AZURE_ENDPOINT,
    openai_api_key=AZURE_KEY,
    deployment_name=AZURE_DEPLOYMENT,
    api_version=AZURE_VERSION,
    temperature=0
)

# Create Retrieval-Augmented Chain
qa_chain = ConversationalRetrievalChain.from_llm(
    llm=chat_model,
    retriever=vector_store.as_retriever()
)

# Chat loop
chat_memory = []
print("\nDocument Q&A System is ready. Type 'exit' to quit.\n")

while True:
    user_input = input("Ask a question about your document: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    try:
        response = qa_chain({"question": user_input, "chat_history": chat_memory})
        print("\nAnswer:", response["answer"])
        chat_memory.append((user_input, response["answer"]))
    except Exception as error:
        print(f"Error: {error}")
