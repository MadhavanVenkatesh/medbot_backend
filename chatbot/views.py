import re

from  django.http import HttpResponse, JsonResponse
from django.shortcuts import render
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
from sentence_transformers import SentenceTransformer
from pymongo import MongoClient
from pymongo.server_api import ServerApi
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_community.llms import HuggingFaceEndpoint
from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings
from langchain.prompts import PromptTemplate
from googletrans import Translator
from googletrans.constants import LANGUAGES
import math
from django.conf import settings

hf_key = settings.HF_KEY
mongodb_url = settings.MONGODB_URL

WORDS_PER_PHRASE = 3
MIN_FOREIGN_PHRASES = 2
MIN_SCORE = 0.7
# Create your views here.

translator = Translator()
@api_view(['POST'])
def query(request):
    text=request.data.get('query')
    print("TEXT",request.data)
    text, response_language=translate_patient_query(text)
    print("",text)
    # text="Who are manufacturers of glucosamine"
    # model = SentenceTransformer('intfloat/e5-small-v2')
    # embeddings = model.encode(text).tolist()
    # print(embeddings)
    client = MongoClient(mongodb_url,server_api=ServerApi('1'))
    try:
        client.admin.command('ping')
        print("Pinged your deployment. You successfully connected to MongoDB!")
    except Exception as e:
        print(e)
    embeddings = HuggingFaceInferenceAPIEmbeddings(
        api_key=hf_key, model_name="intfloat/e5-small-v2")
    db = client.medical
    drugs = db.drugs
    cache = db.cache
    exact_cached_query = cache.find_one({'question':normalize_query(str(text))})
    if exact_cached_query is None:
        vectorStore = MongoDBAtlasVectorSearch(collection=drugs,embedding=embeddings,embedding_key="embeddings",text_key="text",index_name='vector_index')

        llm = HuggingFaceEndpoint(
        endpoint_url="mistralai/Mixtral-8x7B-Instruct-v0.1",
        task="text-generation",
        max_new_tokens=250,
        huggingfacehub_api_token=hf_key
        )
        template = """Use the following pieces of context to answer the question at the end.Respond entirely in {response_language} if response language is not mentioned in query.Explain the answer in a few lines with a warm and considerate tone.Say "Hope I could help you!" at the end of the answer.If you don't know the answer, just say "I don't have enough information, I am sorry I couldn't assist you.",don't try to make up an answer. Always check if answer is ethical and if it is a serious issue kindly advice to consult the exact type of doctor
        {context}
        Question: {question}
        Helpful Answer:"""
        QA_CHAIN_PROMPT = PromptTemplate.from_template(template).partial(response_language=response_language)
        def query_data(query):
        # docs = vectorStore.similarity_search(query, K=3)
        # as_output = docs[0].page_content
        # print('docs')
        # print(docs[0])
            retr_results = vectorStore.similarity_search_with_relevance_scores(query,k=10)
            relevant_docs = [doc for doc, score in retr_results if score >= MIN_SCORE]
            
            if not relevant_docs:
                ans = "I don't have enough information"
                return ans
            else:
                context = "\n\n".join(doc.page_content for doc in relevant_docs)
                formatted_prompt = QA_CHAIN_PROMPT.format(question=text,context=context)
                ans = llm.invoke(formatted_prompt).strip()
            print(relevant_docs)
            return ans
        ans=query_data(text)
        cache.insert_one({"question":normalize_query(str(text)),"answer":ans})
        # print(ans)
        return Response({
                        "message": ans
                    }, status=status.HTTP_200_OK)
    else:
        ans=exact_cached_query["answer"]
        # print(ans)
        return Response({"message": ans}, status=status.HTTP_200_OK)







def normalize_query(text):

    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def direct_translation(text):
    return translator.translate(text,dest="en").text


def create_phrases(text, words_per_phrase=WORDS_PER_PHRASE):

    words = text.split()

    if len(words) <= words_per_phrase:
        return [text]

    number_of_phrases = math.ceil(
        len(words) / words_per_phrase
    )

    base_size, remainder = divmod(
        len(words), number_of_phrases
    )

    phrases = []
    start = 0

    for i in range(number_of_phrases):

        size = base_size + (1 if i < remainder else 0)

        phrases.append(
            " ".join(words[start:start + size])
        )

        start += size

    return phrases


def detect_phrase_languages(phrases):
    detections = translator.detect(phrases)
    if not isinstance(detections, (list, tuple)):
        detections = [detections]
    results = []
    for phrase, detection in zip(phrases, detections):
        results.append({
            "phrase": phrase,
            "language": detection.lang,
            "confidence": getattr(detection, "confidence", None)
        })

    return results


def group_language_phrases(detections):

    runs = []
    for item in detections:
        language = item["language"]
        if runs and runs[-1]["language"] == language:
            runs[-1]["phrases"].append(item["phrase"])

        else:
            runs.append({"language": language,
                "phrases": [item["phrase"]]})

    for run in runs:
        run["text"] = " ".join(run["phrases"])

    return runs


def detect_code_mixing(runs):

    if len(runs) < 2:
        return False

    initial_language = runs[0]["language"]
    foreign_count = sum(
        1 for run in runs[1:]
        if run["language"] != initial_language
    )
    is_mixed = foreign_count >= MIN_FOREIGN_PHRASES

    return is_mixed


def translate_mixed_phrases(runs):

    non_english_runs = [
        run for run in runs
        if run["language"] != "en"
    ]

    if not non_english_runs:
        return " ".join(run["text"] for run in runs)

    phrases_to_translate = [
        run["text"] for run in non_english_runs
    ]
    translations = translator.translate(
        phrases_to_translate,
        src="auto",
        dest="en"
    )

    if not isinstance(translations, (list, tuple)):
        translations = [translations]

    translated_iterator = iter(translations)
    final_parts = []

    for run in runs:

        if run["language"] == "en":
            final_parts.append(run["text"])

        else:
            translated = next(translated_iterator)
            final_parts.append(translated.text)

    return " ".join(final_parts)


def translate_patient_query(text):

    if not text or not text.strip():
        return "", "English"

    try:

        phrases = create_phrases(text)

        if len(phrases) < 2:
            translated = direct_translation(text)
            detection = translator.detect(text)
            response_language = LANGUAGES.get(detection.lang, "english").title()

            return translated, response_language

        detections = detect_phrase_languages(phrases)
        runs = group_language_phrases(detections)
        is_mixed = detect_code_mixing(runs)

        if is_mixed:
            translated = translate_mixed_phrases(runs)
            response_language = "English"
            return translated ,"English"

        else:
            translated = direct_translation(text)
            detection = translator.detect(text)
            response_language = LANGUAGES.get(detection.lang, "english").title()
            return translated ,response_language

    except Exception as e:
        print("Translation error:", e)
        return direct_translation(text)

