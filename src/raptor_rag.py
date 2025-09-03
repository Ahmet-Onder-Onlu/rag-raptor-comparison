from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.docstore.document import Document
from langchain.schema import HumanMessage
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Dict

class RAPTORSystem:
    def __init__(self, embedding_model: str, llm_model: str, temperature: float, max_clusters: int = 3, max_levels: int = 3):
        self.embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)
        self.llm = ChatGoogleGenerativeAI(model=llm_model, temperature=temperature)
        self.max_clusters = max_clusters
        self.max_levels = max_levels
        self.tree_structure = {}
        self.all_embeddings = []
        self.leaf_documents = []
    
    def build_tree(self, documents: List[Document]):
        print("Building RAPTOR tree...")
        
        # Leaf layer
        self.leaf_documents = documents
        leaf_embeddings = []
        
        print("Creating leaf nodes...")
        for i, doc in enumerate(documents):
            embedding = self.embeddings.embed_query(doc.page_content)
            leaf_embeddings.append(embedding)
            
            self.tree_structure[f"leaf_{i}"] = {
                'content': doc.page_content,
                'embedding': embedding,
                'level': 0,
                'children': None,
                'metadata': doc.metadata
            }
        
        self.all_embeddings = leaf_embeddings
        current_level_docs = documents
        current_level_embeddings = leaf_embeddings
        level = 1
        
        # Recursive summarization
        while len(current_level_docs) > 1 and level <= self.max_levels:
            print(f"Creating level {level}...")
            
            clusters = self._cluster_documents(current_level_embeddings, current_level_docs)
            
            new_level_docs = []
            new_level_embeddings = []
            
            for cluster_id, cluster_docs in clusters.items():
                if len(cluster_docs) > 1:
                    summary = self._summarize_cluster(cluster_docs)
                    summary_embedding = self.embeddings.embed_query(summary)
                    
                    parent_id = f"parent_{level}_{cluster_id}"
                    self.tree_structure[parent_id] = {
                        'content': summary,
                        'embedding': summary_embedding,
                        'level': level,
                        'children': cluster_docs,
                        'metadata': {'cluster_id': cluster_id, 'level': level}
                    }
                    
                    new_doc = Document(page_content=summary, metadata={'level': level})
                    new_level_docs.append(new_doc)
                    new_level_embeddings.append(summary_embedding)
                    self.all_embeddings.append(summary_embedding)
            
            current_level_docs = new_level_docs
            current_level_embeddings = new_level_embeddings
            level += 1
        
        print(f"RAPTOR tree completed with {level-1} levels.")
        return self.tree_structure
    
    def _cluster_documents(self, embeddings: List, documents: List[Document]) -> Dict:
        if len(embeddings) <= self.max_clusters:
            return {0: documents}
        
        n_clusters = min(self.max_clusters, len(embeddings))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(embeddings)
        
        clusters = {}
        for i, label in enumerate(cluster_labels):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(documents[i])
        
        return clusters
    
    def _summarize_cluster(self, documents: List[Document]) -> str:
        combined_text = "\n\n".join([doc.page_content for doc in documents])
        
        prompt = f"""
        Aşağıdaki bitkisel takviye bilgilerini özetleyerek ana noktaları çıkarın:

        {combined_text}

        ÖZET (Ana etken maddeler, farmakolojik etkiler ve ürün bilgilerini içerecek şekilde):
        """
        
        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            return response.content
        except Exception as e:
            print(f"Summarization error: {e}")
            return combined_text[:500] + "..."
    
    def retrieve_relevant_docs(self, query: str, top_k: int = 5) -> List[Document]:
        query_embedding = self.embeddings.embed_query(query)
        
        similarities = []
        node_contents = []
        node_metadata = []
        
        for node_id, node_data in self.tree_structure.items():
            similarity = cosine_similarity([query_embedding], [node_data['embedding']])[0][0]
            similarities.append(similarity)
            node_contents.append(node_data['content'])
            node_metadata.append({
                'node_id': node_id,
                'level': node_data['level'],
                **node_data.get('metadata', {})
            })
        
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        relevant_docs = []
        for idx in top_indices:
            doc = Document(
                page_content=node_contents[idx],
                metadata=node_metadata[idx]
            )
            relevant_docs.append(doc)
        
        return relevant_docs
    
    def query(self, question: str, prompt_template: str, top_k: int = 3):
        relevant_docs = self.retrieve_relevant_docs(question, top_k)
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        formatted_prompt = prompt_template.format(context=context, question=question)
        response = self.llm.invoke([HumanMessage(content=formatted_prompt)])
        
        return {
            'answer': response.content,
            'source_documents': relevant_docs
        }