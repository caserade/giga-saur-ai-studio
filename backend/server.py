from fastapi import FastAPI, APIRouter, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
import asyncio
import base64
import cv2
import numpy as np
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uuid
from datetime import datetime
import fal_client
from emergentintegrations.llm.chat import LlmChat, UserMessage
from moviepy.editor import ImageSequenceClip, concatenate_videoclips
from PIL import Image, ImageEnhance, ImageFilter
import io
import json
import tempfile
import tensorflow as tf
from sklearn.cluster import KMeans

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Define Models
class ArtGenerationRequest(BaseModel):
    prompt: str
    style: str = "furry"  # "furry", "anthropomorphic", "fat_furs"
    generator: str = "gemini"  # "gemini" or "fal"
    weight_category: Optional[str] = "overweight"  # "slim", "overweight", "heavy", "extra_heavy"

class WeightMorphRequest(BaseModel):
    base_art_id: str  # ID of the base artwork to morph
    target_weight: str  # "overweight", "heavy", "extra_heavy", "extreme"
    morph_steps: int = 5  # Number of intermediate steps
    maintain_character: bool = True  # Keep character features consistent

class MorphingSequence(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    base_art_id: str
    target_weight: str
    morph_steps: int
    sequence_images: List[str] = []  # List of base64 encoded images or URLs
    current_step: int = 0
    status: str = "generating"  # "generating", "completed", "failed"
    created_at: datetime = Field(default_factory=datetime.utcnow)

class CharacterAnalysis(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    art_id: str
    body_composition: Dict[str, float] = {}  # belly_size, limb_thickness, etc.
    character_features: Dict[str, Any] = {}  # species, clothing, colors, etc.
    weight_analysis: Dict[str, float] = {}  # current_weight_level, fat_distribution, etc.
    anatomy_points: List[Dict[str, float]] = []  # key body landmarks
    animation_potential: Dict[str, float] = {}  # breathing, jiggle, bounce factors
    created_at: datetime = Field(default_factory=datetime.utcnow)

class VideoGenerationRequest(BaseModel):
    morphing_sequence_id: str
    animation_type: str = "weight_gain"  # "weight_gain", "breathing", "bounce", "jiggle"
    video_settings: Dict[str, Any] = {
        "fps": 24,
        "duration": 3.0,
        "loop": True,
        "smooth_transitions": True,
        "breathing_effect": True,
        "jiggle_physics": True
    }

class WeightGainVideo(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    morphing_sequence_id: str
    character_analysis_id: Optional[str] = None
    animation_type: str
    video_settings: Dict[str, Any] = {}
    video_data: Optional[str] = None  # base64 encoded video
    video_url: Optional[str] = None
    frame_count: int = 0
    duration: float = 0.0
    status: str = "generating"  # "generating", "completed", "failed"
    created_at: datetime = Field(default_factory=datetime.utcnow)

class ArtGenerationResponse(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    prompt: str
    style: str
    generator: str
    image_url: Optional[str] = None
    image_data: Optional[str] = None  # base64 encoded
    status: str = "completed"
    created_at: datetime = Field(default_factory=datetime.utcnow)
    morphing_sequences: List[str] = []  # List of morphing sequence IDs

class StatusCheck(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class StatusCheckCreate(BaseModel):
    client_name: str

# Helper function to analyze character from image and create morphing prompts
def create_morphing_prompts(original_prompt: str, current_weight: str, target_weight: str, steps: int) -> List[str]:
    """Generate progressive weight gain prompts for morphing sequence"""
    
    weight_progression = {
        "slim": 1,
        "overweight": 2, 
        "heavy": 3,
        "extra_heavy": 4,
        "extreme": 5
    }
    
    weight_descriptions = {
        1: "slim, athletic build, lean physique",
        2: "slightly chubby, soft curves, small belly", 
        3: "chubby, round belly, thick thighs, soft body",
        4: "very chubby, large belly, very thick build, heavy set",
        5: "extremely chubby, massive belly, very heavy build, immobile size"
    }
    
    current_level = weight_progression.get(current_weight, 2)
    target_level = weight_progression.get(target_weight, 4)
    
    if target_level <= current_level:
        target_level = current_level + 2  # Ensure we're gaining weight
    
    prompts = []
    step_size = (target_level - current_level) / steps
    
    for i in range(steps + 1):
        weight_level = current_level + (step_size * i)
        weight_level = min(5, max(1, weight_level))  # Clamp between 1-5
        
        # Interpolate between weight descriptions
        lower_level = int(weight_level)
        upper_level = min(5, lower_level + 1)
        
        if lower_level == upper_level:
            weight_desc = weight_descriptions[lower_level]
        else:
            # Blend descriptions for smoother transitions
            blend_factor = weight_level - lower_level
            if blend_factor < 0.5:
                weight_desc = weight_descriptions[lower_level]
            else:
                weight_desc = weight_descriptions[upper_level]
        
        # Extract character details from original prompt (remove weight-related terms)
        clean_prompt = original_prompt
        for weight_term in ["slim", "chubby", "fat", "heavy", "overweight", "thick", "large belly", "round belly"]:
            clean_prompt = clean_prompt.replace(weight_term, "").strip()
        
        morphed_prompt = f"{clean_prompt}, {weight_desc}, anthropomorphic furry character, detailed fur texture, high quality digital art, consistent character design, same character appearance"
        prompts.append(morphed_prompt)
    
    return prompts

# Generate morphing sequence using Gemini
async def generate_morphing_sequence(base_art_id: str, target_weight: str, morph_steps: int) -> MorphingSequence:
    try:
        # Get base artwork from database
        base_art = await db.art_generations.find_one({"id": base_art_id})
        if not base_art:
            raise HTTPException(status_code=404, detail="Base artwork not found")
        
        morphing_seq = MorphingSequence(
            base_art_id=base_art_id,
            target_weight=target_weight,
            morph_steps=morph_steps,
            status="generating"
        )
        
        # Store initial sequence in database
        await db.morphing_sequences.insert_one(morphing_seq.dict())
        
        # Create morphing prompts
        original_prompt = base_art.get("prompt", "anthropomorphic character")
        current_weight = "overweight"  # Default assumption
        morph_prompts = create_morphing_prompts(original_prompt, current_weight, target_weight, morph_steps)
        
        emergent_key = os.environ.get('EMERGENT_LLM_KEY')
        if not emergent_key:
            raise HTTPException(status_code=500, detail="EMERGENT_LLM_KEY not found")
        
        generated_images = []
        
        # Generate each step in the morphing sequence
        for i, prompt in enumerate(morph_prompts):
            try:
                chat = LlmChat(api_key=emergent_key, session_id=str(uuid.uuid4()), system_message="You are an expert digital artist specializing in anthropomorphic art with consistent character design.")
                chat = chat.with_model("gemini", "gemini-2.5-flash-image-preview").with_params(modalities=["image", "text"])
                
                # For consistency, include reference to maintain same character
                enhanced_prompt = f"{prompt}, maintain exact same character appearance, same face, same species, same clothing style, same color scheme, progressive weight gain sequence step {i+1}"
                
                msg = UserMessage(text=enhanced_prompt)
                text, images = await chat.send_message_multimodal_response(msg)
                
                if images and len(images) > 0:
                    generated_images.append(images[0]['data'])
                    morphing_seq.current_step = i + 1
                    
                    # Update progress in database
                    await db.morphing_sequences.update_one(
                        {"id": morphing_seq.id},
                        {"$set": {"current_step": i + 1, "sequence_images": generated_images}}
                    )
                else:
                    logging.warning(f"No image generated for morph step {i+1}")
                    
            except Exception as e:
                logging.error(f"Error generating morph step {i+1}: {str(e)}")
                continue
        
        # Update final status
        morphing_seq.sequence_images = generated_images
        morphing_seq.status = "completed" if generated_images else "failed"
        
        await db.morphing_sequences.update_one(
            {"id": morphing_seq.id},
            {"$set": {"sequence_images": generated_images, "status": morphing_seq.status}}
        )
        
        # Update base artwork to reference this morphing sequence
        await db.art_generations.update_one(
            {"id": base_art_id},
            {"$push": {"morphing_sequences": morphing_seq.id}}
        )
        
        return morphing_seq
        
    except Exception as e:
        logging.error(f"Morphing sequence generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Morphing generation failed: {str(e)}")
def enhance_furry_prompt(prompt: str, style: str, weight_category: str) -> str:
    style_modifiers = {
        "furry": "anthropomorphic furry character, detailed fur texture",
        "anthropomorphic": "anthropomorphic animal character, humanoid features",
        "fat_furs": "chubby anthropomorphic furry character, soft round features, cute and cuddly"
    }
    
    weight_modifiers = {
        "slim": "athletic build",
        "overweight": "chubby, soft curves, round belly",
        "heavy": "very chubby, large belly, thick thighs",
        "extra_heavy": "extremely chubby, very large belly, very thick build"
    }
    
    base_style = style_modifiers.get(style, style_modifiers["furry"])
    weight_desc = weight_modifiers.get(weight_category, weight_modifiers["overweight"])
    
    enhanced_prompt = f"{prompt}, {base_style}, {weight_desc}, high quality digital art, detailed shading, vibrant colors, professional artwork style similar to DeviantArt bassxx"
    
    return enhanced_prompt

# Gemini Image Generation
async def generate_with_gemini(prompt: str, style: str, weight_category: str):
    try:
        enhanced_prompt = enhance_furry_prompt(prompt, style, weight_category)
        
        emergent_key = os.environ.get('EMERGENT_LLM_KEY')
        if not emergent_key:
            raise HTTPException(status_code=500, detail="EMERGENT_LLM_KEY not found")
        
        chat = LlmChat(api_key=emergent_key, session_id=str(uuid.uuid4()), system_message="You are an expert digital artist specializing in anthropomorphic art.")
        chat = chat.with_model("gemini", "gemini-2.5-flash-image-preview").with_params(modalities=["image", "text"])
        
        msg = UserMessage(text=enhanced_prompt)
        text, images = await chat.send_message_multimodal_response(msg)
        
        if images and len(images) > 0:
            return {
                "image_data": images[0]['data'],
                "mime_type": images[0]['mime_type'],
                "text_response": text
            }
        else:
            raise HTTPException(status_code=500, detail="No image generated")
            
    except Exception as e:
        logging.error(f"Gemini generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Gemini generation failed: {str(e)}")

# FAL.AI Image Generation  
async def generate_with_fal(prompt: str, style: str, weight_category: str):
    try:
        enhanced_prompt = enhance_furry_prompt(prompt, style, weight_category)
        
        # Use a furry-focused model on FAL
        handler = await fal_client.submit_async(
            "fal-ai/flux/dev",
            arguments={
                "prompt": enhanced_prompt,
                "image_size": "square_hd",
                "num_inference_steps": 28,
                "guidance_scale": 3.5,
                "seed": None,
                "enable_safety_checker": True
            }
        )
        
        result = await handler.get()
        
        if result and result.get('images') and len(result['images']) > 0:
            image_url = result['images'][0]['url']
            return {
                "image_url": image_url,
                "result": result
            }
        else:
            raise HTTPException(status_code=500, detail="No image generated")
            
    except Exception as e:
        logging.error(f"FAL generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"FAL generation failed: {str(e)}")

# Add your routes to the router instead of directly to app
@api_router.get("/")
async def root():
    return {"message": "Furry Art Generator API Ready!"}

@api_router.post("/generate-art", response_model=ArtGenerationResponse)
async def generate_art(request: ArtGenerationRequest):
    try:
        art_response = ArtGenerationResponse(
            prompt=request.prompt,
            style=request.style,
            generator=request.generator
        )
        
        if request.generator == "gemini":
            result = await generate_with_gemini(request.prompt, request.style, request.weight_category)
            art_response.image_data = result["image_data"]
            
        elif request.generator == "fal":
            result = await generate_with_fal(request.prompt, request.style, request.weight_category)
            art_response.image_url = result["image_url"]
            
        else:
            raise HTTPException(status_code=400, detail="Invalid generator. Use 'gemini' or 'fal'")
        
        # Store in database
        art_dict = art_response.dict()
        await db.art_generations.insert_one(art_dict)
        
        return art_response
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Art generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Art generation failed: {str(e)}")

@api_router.post("/create-morphing", response_model=MorphingSequence)
async def create_morphing_sequence(request: WeightMorphRequest):
    """Create a weight gain morphing sequence from existing artwork"""
    try:
        morphing_seq = await generate_morphing_sequence(
            request.base_art_id,
            request.target_weight, 
            request.morph_steps
        )
        return morphing_seq
        
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Morphing creation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Morphing creation failed: {str(e)}")

@api_router.get("/morphing/{morphing_id}", response_model=MorphingSequence)
async def get_morphing_sequence(morphing_id: str):
    """Get a specific morphing sequence"""
    try:
        morphing_seq = await db.morphing_sequences.find_one({"id": morphing_id})
        if not morphing_seq:
            raise HTTPException(status_code=404, detail="Morphing sequence not found")
        return MorphingSequence(**morphing_seq)
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Morphing retrieval error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to retrieve morphing sequence")

@api_router.get("/morphing", response_model=List[MorphingSequence])
async def get_all_morphing_sequences():
    """Get all morphing sequences"""
    try:
        morphing_seqs = await db.morphing_sequences.find().sort("created_at", -1).limit(20).to_list(20)
        return [MorphingSequence(**seq) for seq in morphing_seqs]
    except Exception as e:
        logging.error(f"Morphing sequences fetch error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch morphing sequences")

@api_router.delete("/morphing/{morphing_id}")
async def delete_morphing_sequence(morphing_id: str):
    """Delete a morphing sequence"""
    try:
        result = await db.morphing_sequences.delete_one({"id": morphing_id})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Morphing sequence not found")
        return {"message": "Morphing sequence deleted successfully"}
    except HTTPException:
        raise
    except Exception as e:
        logging.error(f"Morphing deletion error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to delete morphing sequence")

@api_router.get("/gallery", response_model=List[ArtGenerationResponse])
async def get_gallery():
    try:
        art_pieces = await db.art_generations.find().sort("created_at", -1).limit(20).to_list(20)
        
        # For each art piece, populate morphing sequences if any
        for art in art_pieces:
            if "morphing_sequences" not in art:
                art["morphing_sequences"] = []
        
        return [ArtGenerationResponse(**art) for art in art_pieces]
    except Exception as e:
        logging.error(f"Gallery fetch error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to fetch gallery")

@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.dict()
    status_obj = StatusCheck(**status_dict)
    _ = await db.status_checks.insert_one(status_obj.dict())
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    status_checks = await db.status_checks.find().to_list(1000)
    return [StatusCheck(**status_check) for status_check in status_checks]

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()