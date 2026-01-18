#!/usr/bin/env python3

import argparse
import json
import string
from nltk.stem import PorterStemmer
import invertedIndex




def main() -> None:
    stopwords = invertedIndex.load_stopwords()
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")

    tf_parser = subparsers.add_parser("tf", help="Get term frequency")
    tf_parser.add_argument("doc_id", type=str, help="Document ID")
    tf_parser.add_argument("term", type=str, help="Search term")

    idf_parser = subparsers.add_parser("idf", help="Get inverse document frequency")
    idf_parser.add_argument("term", type=str, help="Search term")

    tfidf_parser = subparsers.add_parser("tfidf", help="Get TF-IDF")
    tfidf_parser.add_argument("doc_id", type=str, help="Document ID")
    tfidf_parser.add_argument("term", type=str, help="Search term")

    bm25idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")

    bm25tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF score for a given document ID and term")
    bm25tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25tf_parser.add_argument("k1", type=float, nargs='?', default=invertedIndex.BM25_K1, help="Tunable BM25 K1 parameter")
    bm25tf_parser.add_argument("b", type=float, nargs='?', default=invertedIndex.BM25_B, help="Tunable BM25 b parameter")

    subparsers.add_parser("build", help="Build Inverted Index")

    args = parser.parse_args()
    max_movies = 5
    index = None
    
    match args.command:
        case "search":
            print(f"Searching for: {args.query}")
            if index is None:
                index = invertedIndex.InvertedIndex()
                index.load()       
            search_tokens = stem_tokens(remove_stopwords(stopwords, clean_string(args.query).split()))
            texts = []
            for token in search_tokens:
                results = index.get_documents(token)
                for doc_id in results:
                    movie = index.get_movie(doc_id)
                    title = movie['title']
                    texts.append(f"{title}")
                    if len(texts) >= max_movies:
                        break
            print_movies(texts)
        case "build":
            index = invertedIndex.InvertedIndex()
            index.build()
            print("Inverted Index built successfully.")
            index.save()
            print("Inverted Index saved to cache.")
        case "tf":
            if index is None:
                index = invertedIndex.InvertedIndex()
                index.load()  
            doc_id = args.doc_id
            term = args.term
            tf = index.get_tf(doc_id, term)
            print(f"Term Frequency of '{term}' in document '{doc_id}': {tf}")
        case "idf":
            if index is None:
                index = invertedIndex.InvertedIndex()
                index.load()  
            term = args.term
            idf = index.get_idf(term)
            print(f"Inverse Document Frequency of '{term}': {idf:.2f}")
        case "tfidf":
            if index is None:
                index = invertedIndex.InvertedIndex()
                index.load()  
            doc_id = args.doc_id
            term = args.term
            tfidf = index.get_tfidf(doc_id, term)
            print(f"TF-IDF of '{term}' in document '{doc_id}': {tfidf:.2f}")
        case "bm25idf":
            if index is None:
                index = invertedIndex.InvertedIndex()
                index.load()  
            term = args.term
            bm25_idf = index.get_bm25_idf(term)
            print(f"BM25 IDF of '{term}': {bm25_idf:.2f}")        
        case "bm25tf":
            if index is None:
                index = invertedIndex.InvertedIndex()
                index.load()  
            doc_id = args.doc_id
            term = args.term
            k1 = args.k1
            b = args.b
            bm25_tf = index.get_bm25_tf(doc_id, term, k1, b)
            print(f"BM25 TF of '{term}' in document '{doc_id}': {bm25_tf:.2f}")
        case _:
            
            parser.print_help()

def stem_tokens(tokens: list[str]) -> list[str]:
    stemmer = PorterStemmer()
    return [stemmer.stem(token) for token in tokens]

def remove_stopwords(stopwords: list[str], words: list[str]) -> list[str]:
    return [word for word in words if word not in stopwords]

def clean_string(term: string) -> str:
    deletion_table = str.maketrans("","",string.punctuation)
    return term.lower().translate(deletion_table)

def found_token(tokens: list[str], movie_title: str) -> bool:  
    for search_query in tokens:
        if search_query in movie_title:
            return True
    return False

def print_movies(movie_titles: list[str]) -> int:
    for i, movie in enumerate(movie_titles, 1):
        print(f"{i}. {movie}")


if __name__ == "__main__":
    main()
