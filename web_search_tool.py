from typing import List, Dict
from crew.config import SerpAPI, MAX_WEB_RESULTS
from serpapi import GoogleSearch

def serpapi_search(query: str, api_key: str, num: int = 5):
    search = GoogleSearch({
        "q": query,
        "api_key": api_key,
        "num": num
    })
    results = search.get_dict()
    return results.get("organic_results", [])

