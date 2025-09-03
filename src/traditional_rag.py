from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.docstore.document import Document
from typing import List
import os

class TraditionalRAG:
    def __init__(self, embedding_model: str, llm_model: str, temperature: float, persist_dir: str, collection_name: str):
        self.embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)
        self.llm = ChatGoogleGenerativeAI(model=llm_model, temperature=temperature)
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.vectorstore = None
        self.qa_chain = None
    
    def create_vectorstore(self, documents: List[Document], force_recreate: bool = False):
        os.makedirs(self.persist_dir, exist_ok=True)
        
        if force_recreate or not os.path.exists(os.path.join(self.persist_dir, "chroma.sqlite3")):
            print("Creating new vector store...")
            self.vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.persist_dir,
                collection_name=self.collection_name
            )
        else:
            print("Loading existing vector store...")
            self.vectorstore = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embeddings,
                collection_name=self.collection_name
            )
    
    def setup_qa_chain(self, prompt_template: str, top_k: int = 3):
        if self.vectorstore is None:
            raise ValueError("Vector store not created. Call create_vectorstore first.")
        
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k}
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )
    
    def query(self, question: str):
        if self.qa_chain is None:
            raise ValueError("QA chain not setup. Call setup_qa_chain first.")
        
        result = self.qa_chain.invoke({"query": question})
        return {
            'answer': result['result'],
            'source_documents': result['source_documents']
        }