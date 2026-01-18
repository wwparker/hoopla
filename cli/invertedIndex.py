
import json
import math
import os
import pickle
import string
from collections import Counter
from nltk.stem import PorterStemmer

BM25_K1 = 1.5
BM25_B = 0.75

class InvertedIndex:
    def __init__(self):
        self.index = {}
        self.docmap = {}
        self.term_frequencies = {}
        self.doc_lengths = {}
    
    def __add_document(self, doc_id, text):
        tokens = tokenize_text(text)
        self.doc_lengths[doc_id] = len(tokens)
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)    
            if token == "trapper":
                pass
            self.term_frequencies[doc_id][token] += 1

    def __get_avg_doc_length(self) -> float:
        total_length = sum(self.doc_lengths.values())
        num_docs = len(self.doc_lengths)    
        if num_docs > 0:
            return total_length / num_docs 
        else:
            return 0
        
    def get_documents(self, term):
        return sorted(self.index.get(term, set()))

    def get_movie(self, doc_id):
        return self.docmap.get(doc_id, "")
    
    def get_tf(self, doc_id: str, term: str) -> int:
        token = tokenize_text(term)
        if len(token) > 1:
            raise ValueError("Term must be a single token")
        term = token[0]
        doc_id = int(doc_id)
        return self.term_frequencies[doc_id][term]
    
    def get_idf(self, term: str) -> float:
        token = tokenize_text(term)
        if len(token) > 1:
            raise ValueError("Term must be a single token")
        term = token[0]
        doc_count = len(self.docmap)
        term_doc_count  = len(self.index.get(term, []))
        idf = math.log((doc_count + 1)/ (term_doc_count  + 1))
        return idf

    def get_tfidf(self, doc_id: str, term: str) -> float:
        tf = self.get_tf(doc_id, term)
        idf = self.get_idf(term)
        return tf * idf
    
    def get_bm25_idf(self, term: str) -> float:
        token = tokenize_text(term)
        if len(token) > 1:
            raise ValueError("Term must be a single token")
        term = token[0]
        N = len(self.docmap)
        df  = len(self.index.get(term, []))
        bm25_idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
        return bm25_idf

    def get_bm25_tf(self, doc_id: str, term: str, k1 = BM25_K1, b = BM25_B) -> float:
        length_norm = 1 - b + b * (self.doc_lengths[doc_id] / self.__get_avg_doc_length())
        tf = self.get_tf(doc_id, term)
        saturated_tf = (tf * (k1 + 1)) / (tf + k1 * length_norm)
        return saturated_tf
    
    def build(self) -> None:
        movies = load_movies()
        for movie in movies:
            doc_id = movie['id']
            doc_desc = f"{movie['title']} {movie['description']}"
            self.docmap[doc_id] = movie
            self.term_frequencies[doc_id] = Counter()
            if doc_id == 424:
                pass
            self.__add_document(doc_id, doc_desc)

    def save(self,) -> None:
        if not os.path.exists("cache"):
            os.makedirs("cache")
        with open("cache/index.pkl", "wb") as file:
            pickle.dump(self.index, file)
        with open("cache/docmap.pkl", "wb") as file:
            pickle.dump(self.docmap, file)
        with open("cache/term_frequencies.pkl", "wb") as file:
            pickle.dump(self.term_frequencies, file)
        with open("cache/doc_lengths.pkl", "wb") as file:
            pickle.dump(self.doc_lengths, file)

    def load(self,) -> None:
        with open("cache/index.pkl", "rb") as file:
            self.index = pickle.load(file)
        with open("cache/docmap.pkl", "rb") as file:
            self.docmap = pickle.load(file)
        with open("cache/term_frequencies.pkl", "rb") as file:
            self.term_frequencies = pickle.load(file)
        with open("cache/doc_lengths.pkl", "rb") as file:
            self.doc_lengths = pickle.load(file)

def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

def tokenize_text(text: str) -> list[str]:
    text = preprocess_text(text)
    tokens = text.split()
    valid_tokens = []
    for token in tokens:
        if token:
            valid_tokens.append(token)
    stop_words = load_stopwords()
    filtered_words = []
    for word in valid_tokens:
        if word not in stop_words:
            filtered_words.append(word)
    stemmer = PorterStemmer()
    stemmed_words = []
    for word in filtered_words:
        stemmed_words.append(stemmer.stem(word))
    return stemmed_words

def load_stopwords() -> list[str]:
    with open("data/stopwords.txt", "r") as f:
        return f.read().splitlines()
    
def load_movies() -> list[dict]:
    with open("data/movies.json", "r") as f:
        data = json.load(f)
    return data["movies"]

