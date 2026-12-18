# Smart Healthcare Companion
An AI-powered conversational medical assistant that combines Natural Language Processing (NLP), semantic vector search, and a structured medical knowledge base to make medicine-related information more accessible.

## Overview

Access to reliable medical information is an important aspect of improving medical literacy and enabling informed participation in personal healthcare. However, finding relevant information about medicines, their uses, potential side effects, precautions, and adverse drug reactions can involve navigating multiple sources and interpreting complex medical terminology. Also due to population being comfortable with regional languages, accessing them through English also becomes restrictive. 

This project aims to address this challenge through an intelligent conversational healthcare companion that enables users to access relevant medical information through natural language queries.
The system maintains a structured knowledge base containing medicine-related information, including generic names, drug classifications, manufacturers, therapeutic uses, benefits, potential side effects, usage instructions, mechanisms of action, and adverse drug interactions.

By integrating conversational AI, transformer-based embeddings, and semantic vector retrieval, the system aims to reduce the effort required to access relevant medication information and improve the accessibility of medical knowledge.

## Application Workflow

The system follows a conversational retrieval pipeline:

```text
User Query
    |
    v
Query Embedding (E5-small-v2)
    |
    v
MongoDB Atlas Vector Search
    |
    v
KNN Retrieval
    |
    v
Relevant Medical Information
    |
    v
Response Generation
    |
    v
User
```

This workflow allows users to retrieve relevant medicine-related information through natural language queries without depending exclusively on exact keyword matching.

## Associated Publication

**A Smart Healthcare Companion with Tesseract OCR and KNN Integration**

Research work presented at ICTEAH 2024.

The research explores conversational AI, transformer-based embeddings, vector indexing, KNN retrieval, and medical information accessibility.

## Medical Disclaimer

This project is intended for informational and experimental purposes.

Users should consult qualified healthcare professionals before making medical decisions.
