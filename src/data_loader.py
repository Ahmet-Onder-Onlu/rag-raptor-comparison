import pandas as pd
from langchain.docstore.document import Document
from typing import List
import os

class DataLoader:
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.df = None
    
    def load_excel(self) -> pd.DataFrame:
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Excel file not found: {self.file_path}")
        
        self.df = pd.read_excel(self.file_path)
        return self.df
    
    def create_documents(self) -> List[Document]:
        if self.df is None:
            self.load_excel()
        
        documents = []
        for index, row in self.df.iterrows():
            content = f"""BITKI ADI: {row['Bitki Adı']}
LATINCE ADI: {row['Latince Adı']}
ETKEN MADDE: {row['Etken Madde']}
FARMAKOLOJIK ETKI: {row['Farmakolojik Etki']}
ÜRÜN ADI: {row['Ürün Adı']}
FIRMA: {row['Firma']}"""

            doc = Document(
                page_content=content,
                metadata={
                    "row_id": index,
                    "bitki_adi": row['Bitki Adı'],
                    "latince_adi": row['Latince Adı'],
                    "etken_madde": row['Etken Madde'],
                    "farmakolojik_etki": row['Farmakolojik Etki'],
                    "urun_adi": row['Ürün Adı'],
                    "firma": row['Firma']
                }
            )
            documents.append(doc)
        
        return documents
    
    def get_dataframe(self) -> pd.DataFrame:
        if self.df is None:
            self.load_excel()
        return self.df