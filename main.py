import os
import uuid
from typing import List, Dict, Any, Literal, Optional
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import requests
import json
from pinecone import Pinecone
from dotenv import load_dotenv
from thefuzz import fuzz

# Load environment variables
load_dotenv()

# Initialize FastAPI
app = FastAPI()

# Initialize Pinecone
pinecone_api_key = os.getenv('PINECONE_API_KEY')
if not pinecone_api_key:
    raise ValueError("PINECONE_API_KEY environment variable is not set")

# Initialize Pinecone client
pc = Pinecone(api_key=pinecone_api_key)
 
from sentence_transformers import SentenceTransformer

# Initialize the model (this will download it the first time)
model = SentenceTransformer('all-MiniLM-L6-v2')

def get_embedding(text):
    """Get embedding for text using sentence-transformers"""
    try:
        # Encode the text and convert to list (Pinecone expects list format)
        embedding = model.encode(text, convert_to_numpy=True).tolist()
        return embedding
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Embedding error: {e}")


# Create or connect to Pinecone serverless index (BYOV)
index_name = "project-detection"

# Create new index if it doesn't exist
if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=384,  # dimension for all-MiniLM-L6-v2
        metric="cosine",
        spec={
            "serverless": {
                "cloud": "aws",
                "region": "us-east-1"
            }
        },
    )

# Connect to the index
index = pc.Index(index_name)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://project-detect-lovat.vercel.app", "http://localhost:3000"],  # No trailing slash
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Project topics with their categories
topics = [
    {"topic": "Design and implementation of a smart irrigation system", "category": "IoT"},
    {"topic": "Development of a mobile health monitoring app", "category": "Healthcare"},
    {"topic": "Automated attendance system using facial recognition", "category": "Computer Vision"},
    {"topic": "IoT-based home security system", "category": "IoT"},
    {"topic": "Real-time traffic prediction using machine learning", "category": "Machine Learning"},
    {"topic": "Blockchain-based voting system", "category": "Blockchain"},
    {"topic": "AI-powered chatbot for customer service", "category": "AI"},
    {"topic": "Energy consumption optimization in smart grids", "category": "IoT"},
    {"topic": "Sentiment analysis of social media posts", "category": "NLP"},
    {"topic": "E-commerce product recommendation engine", "category": "Machine Learning"},
    {"topic": "Product Expiry Alert Management System", "category": "Software Engineering"},
    {"topic": "Automation of Online Clearance and Transcript generating process", "category": "Software Engineering"},
    {"topic": "Credit card fraud detection using machine learning techniques", "category": "Machine Learning"},
    {"topic": "Project expire alert and management system", "category": "Software Engineering"},
    {"topic": "Design and implementation of phishing attack", "category": "Cybersecurity"},
    {"topic": "HAIR SALON APPOINTMENT BOOKING APP", "category": "Mobile Development"},
    {"topic": "AI-Powered Course Content Generator for Lecturers", "category": "AI"},
{"topic": "Fitness Tracker with Real-Time Form Correction", "category": "Wearable Technology"},
{"topic": "Virtual Reality Museum Tour Platform", "category": "Virtual Reality"},
{"topic": "Smart Home Energy Optimization System", "category": "IoT"},
{"topic": "Blockchain-Based Supply Chain Transparency Tool", "category": "Blockchain"},
{"topic": "Personalized Meal Planning Mobile App", "category": "Mobile Development"},
{"topic": "AI-Driven Mental Health Chatbot", "category": "AI"},
{"topic": "Augmented Reality Interior Design Visualizer", "category": "Augmented Reality"},
{"topic": "Crowdsourced Public Transport Delay Reporting App", "category": "Mobile Development"},
{"topic": "Automated Code Review Tool for Developers", "category": "Software Development"},
{"topic": "Real-Time Language Translation Earbuds", "category": "Wearable Technology"},
{"topic": "Machine Learning Fraud Detection for E-Commerce", "category": "AI"},
{"topic": "Decentralized Voting System Using Blockchain", "category": "Blockchain"},
{"topic": "Smart Irrigation System for Agriculture", "category": "IoT"},
{"topic": "Virtual Reality Job Training Simulator", "category": "Virtual Reality"},
{"topic": "AI-Powered Personal Finance Advisor", "category": "AI"},
{"topic": "Smart Mirror for Fitness and Health Monitoring", "category": "IoT"},
{"topic": "Mobile App for Local Event Discovery", "category": "Mobile Development"},
{"topic": "AR-Based Historical Site Exploration Tool", "category": "Augmented Reality"},
{"topic": "Predictive Maintenance System for Industrial Equipment", "category": "AI"},
{"topic": "Blockchain-Based Digital Identity Verification", "category": "Blockchain"},
{"topic": "Smart Pet Feeder with Health Monitoring", "category": "IoT"},
{"topic": "Virtual Reality Therapy for Phobia Treatment", "category": "Virtual Reality"},
{"topic": "AI-Enhanced Resume Builder", "category": "AI"},
{"topic": "Mobile App for Community-Driven Recycling", "category": "Mobile Development"},
{"topic": "AR Navigation for Indoor Spaces", "category": "Augmented Reality"},
{"topic": "AI-Driven Customer Support Ticketing System", "category": "AI"},
{"topic": "Blockchain-Powered Crowdfunding Platform", "category": "Blockchain"},
{"topic": "Smart Thermostat with Voice Control", "category": "IoT"},
{"topic": "VR-Based Language Learning Platform", "category": "Virtual Reality"},
{"topic": "AI-Powered Travel Itinerary Planner", "category": "AI"},
{"topic": "Mobile App for Local Artisan Marketplace", "category": "Mobile Development"},
{"topic": "AR Maintenance Guide for Machinery", "category": "Augmented Reality"},
{"topic": "AI-Based Predictive Analytics for Retail", "category": "AI"},
{"topic": "Blockchain Supply Chain for Ethical Sourcing", "category": "Blockchain"},
{"topic": "Smart Waste Management System", "category": "IoT"},
{"topic": "Virtual Reality Art Creation Studio", "category": "Virtual Reality"},
{"topic": "AI-Powered Study Planner for Students", "category": "AI"},
{"topic": "Mobile App for Volunteer Coordination", "category": "Mobile Development"},
{"topic": "AR Try-On for Online Clothing Stores", "category": "Augmented Reality"},
{"topic": "AI-Driven Stock Market Prediction Tool", "category": "AI"},
{"topic": "Blockchain-Based Property Ownership Registry", "category": "Blockchain"},
{"topic": "Smart Parking System with Real-Time Availability", "category": "IoT"},
{"topic": "VR Fitness Coaching Platform", "category": "Virtual Reality"},
{"topic": "AI-Enhanced Job Matching Platform", "category": "AI"},
{"topic": "Mobile App for Neighborhood Safety Alerts", "category": "Mobile Development"},
{"topic": "AR-Based Educational Science Experiments", "category": "Augmented Reality"},
{"topic": "AI-Powered News Summarization Tool", "category": "AI"},
{"topic": "Blockchain Ticketing System for Events", "category": "Blockchain"},
{"topic": "Smart Lighting System for Energy Efficiency", "category": "IoT"},
{"topic": "Virtual Reality Architectural Visualization Tool", "category": "Virtual Reality"},
{"topic": "AI-Driven Content Recommendation Engine", "category": "AI"},
{"topic": "Mobile App for Local Food Delivery", "category": "Mobile Development"},
{"topic": "AR Product Visualization for E-Commerce", "category": "Augmented Reality"},
{"topic": "AI-Based Personal Shopping Assistant", "category": "AI"},
{"topic": "Blockchain-Based Academic Credential Verification", "category": "Blockchain"},
{"topic": "Smart Fridge with Inventory Tracking", "category": "IoT"},
{"topic": "VR-Based Meditation and Mindfulness App", "category": "Virtual Reality"},
{"topic": "AI-Powered Legal Document Analyzer", "category": "AI"},
{"topic": "Mobile App for Carpool Coordination", "category": "Mobile Development"},
{"topic": "AR Repair Guide for Home Appliances", "category": "Augmented Reality"},
{"topic": "AI-Driven Customer Feedback Analysis Tool", "category": "AI"},
{"topic": "Blockchain Charity Donation Tracker", "category": "Blockchain"},
{"topic": "Smart Doorbell with Facial Recognition", "category": "IoT"},
{"topic": "Virtual Reality Flight Simulator for Training", "category": "Virtual Reality"},
{"topic": "AI-Powered Language Pronunciation Coach", "category": "AI"},
{"topic": "Mobile App for Local Farmers Market", "category": "Mobile Development"},
{"topic": "AR Anatomy Learning Tool for Medical Students", "category": "Augmented Reality"},
{"topic": "AI-Based Predictive Healthcare Diagnostics", "category": "AI"},
{"topic": "Blockchain-Based Art Provenance Tracker", "category": "Blockchain"},
{"topic": "Smart Water Monitoring System for Homes", "category": "IoT"},
{"topic": "VR-Based Public Speaking Trainer", "category": "Virtual Reality"},
{"topic": "AI-Driven Marketing Campaign Optimizer", "category": "AI"},
{"topic": "Mobile App for Pet Adoption Services", "category": "Mobile Development"},
{"topic": "AR Furniture Placement Visualizer", "category": "Augmented Reality"},
{"topic": "AI-Powered Code Debugging Assistant", "category": "AI"},
{"topic": "Blockchain Loyalty Rewards Program", "category": "Blockchain"},
{"topic": "Smart Air Quality Monitor for Homes", "category": "IoT"},
{"topic": "Virtual Reality Historical Reenactment App", "category": "Virtual Reality"},
{"topic": "AI-Based Personal Workout Generator", "category": "AI"},
{"topic": "Mobile App for Local Book Swapping", "category": "Mobile Development"},
{"topic": "AR-Based Guided City Tours", "category": "Augmented Reality"},
{"topic": "AI-Driven Supply Chain Forecasting Tool", "category": "AI"},
{"topic": "Blockchain-Based Peer-to-Peer Energy Trading", "category": "Blockchain"},
{"topic": "Smart Security Camera with Motion Alerts", "category": "IoT"},
{"topic": "VR-Based Cooking Instruction Platform", "category": "Virtual Reality"},
{"topic": "AI-Powered Grammar and Style Checker", "category": "AI"},
{"topic": "Mobile App for Local Sports Team Updates", "category": "Mobile Development"},
{"topic": "AR Maintenance Trainer for Technicians", "category": "Augmented Reality"},
{"topic": "AI-Based Predictive Maintenance for Vehicles", "category": "AI"},
{"topic": "Blockchain-Based Digital Collectibles Marketplace", "category": "Blockchain"},
{"topic": "Smart Thermometer for Health Monitoring", "category": "IoT"},
{"topic": "Virtual Reality Team Collaboration Platform", "category": "Virtual Reality"},
{"topic": "AI-Driven Social Media Sentiment Analyzer", "category": "AI"},
{"topic": "Mobile App for Local Charity Events", "category": "Mobile Development"},
{"topic": "AR-Based Virtual Try-On for Jewelry", "category": "Augmented Reality"},
{"topic": "AI-Powered Predictive Sales Forecasting", "category": "AI"},
{"topic": "Blockchain-Based Healthcare Records System", "category": "Blockchain"},
{"topic": "Smart Plant Care System with Sensors", "category": "IoT"},
]

class TopicCheckRequest(BaseModel):
    topic: str
    top_k: int = 5  # Number of similar topics to return
    similarity_type: Literal['semantic', 'text'] = 'semantic'  # Type of similarity to use

class SimilarityResult(BaseModel):
    topic: str
    category: str
    score: float

async def initialize_topics():
    """Initialize the Pinecone index with sample topics if it's empty."""
    try:
        # Check if vectors already exist
        stats = index.describe_index_stats()
        if stats.total_vector_count == 0:
            print("Index is empty, initializing with sample topics...")
            # Generate embeddings for all topics
            vectors = []
            for topic in topics:
                # Get embedding for the topic text
                embedding = get_embedding(topic['topic'])
                
                vector = {
                    'id': str(uuid.uuid4()),
                    'values': embedding,
                    'metadata': {
                        'text': topic['topic'],
                        'category': topic['category']
                    }
                }
                vectors.append(vector)
            
            # Upsert in batches (Pinecone has a limit on batch size)
            batch_size = 100
            for i in range(0, len(vectors), batch_size):
                batch = vectors[i:i + batch_size]
                index.upsert(vectors=batch)
            print(f"Successfully initialized {len(vectors)} topics in Pinecone")
        else:
            print(f"Index already contains {stats.total_vector_count} vectors, skipping initialization")
            
    except Exception as e:
        print(f"Error initializing topics: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to initialize topics: {str(e)}")

@app.on_event("startup")
async def startup_event():
    await initialize_topics()

@app.post("/check_similarity", response_model=List[SimilarityResult])
async def check_similarity(request: TopicCheckRequest):
    print(f"Received request - Topic: {request.topic}, Type: {request.similarity_type}")
    try:
        if request.similarity_type == 'semantic':
            print("Using semantic similarity...")
            # Semantic similarity using Pinecone
            query_embedding = get_embedding(request.topic)
            print("Generated embedding successfully")
            
            # Query Pinecone for similar topics
            results = index.query(
                vector=query_embedding,
                top_k=request.top_k,
                include_metadata=True
            )
            print(f"Pinecone query returned {len(results.matches)} matches")
            
            # Format the results
            similar_topics = []
            for match in results.matches:
                score = float(match.score)
                print(f"Match: {match.metadata['text']} - Score: {score}")
                similar_topics.append(SimilarityResult(
                    topic=match.metadata['text'],
                    category=match.metadata['category'],
                    score=score
                ))
                
            return similar_topics
            
        else:  # Text-based similarity using thefuzz
            print("Using text-based similarity...")
            print(f"Input topic: {request.topic}")
            scored_topics = []
            
            for topic in topics:
                topic_text = topic['topic'].lower()
                input_text = request.topic.lower()
                
                # Use token set ratio for best matching with word order independence
                score = fuzz.token_set_ratio(input_text, topic_text)
                
                print(f"Comparing with: {topic_text}")
                print(f"Score: {score}")
                
                # Add to results if score is above 0
                scored_topics.append(SimilarityResult(
                    topic=topic['topic'],
                    category=topic['category'],
                    score=float(score) / 100  # Convert to 0-1 range
                ))
            
            # Sort by score and return top_k
            return scored_topics[:request.top_k]
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/topics")
async def get_topics():
    """Get all topics from the index."""
    try:
        # Get all vectors (limited to 1000 for demo purposes)
        dummy_embedding = [0] * 384  # Match the dimension of all-MiniLM-L6-v2
        results = index.query(
            vector=dummy_embedding,
            top_k=1000,
            include_metadata=True
        )
        
        topics_list = []
        for match in results.matches:
            topics_list.append({
                'topic': match.metadata['text'],
                'category': match.metadata['category']
            })
            
        return topics_list
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
