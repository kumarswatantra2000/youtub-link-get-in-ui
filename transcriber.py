import os
import torch
import whisper
from transformers import pipeline
import numpy as np

# Check if CUDA is available and set device accordingly
device = "cuda" if torch.cuda.is_available() else "cpu"

def transcribe_audio(audio_path):
    """
    Transcribe audio file using OpenAI's Whisper model.
    
    Args:
        audio_path (str): Path to the audio file
        
    Returns:
        list: List of dictionaries containing transcript segments with timestamps
    """
    try:
        print(f"Transcribing audio using Whisper on {device}...")
        
        # Load Whisper model (using 'base' for a balance of accuracy and speed)
        # Options: 'tiny', 'base', 'small', 'medium', 'large'
        model = whisper.load_model("base", device=device)
        
        # Transcribe the audio
        result = model.transcribe(audio_path, fp16=False)
        
        # Process the segments with timestamps
        transcript = []
        for segment in result["segments"]:
            # Convert seconds to HH:MM:SS format
            start_time = format_timestamp(segment["start"])
            end_time = format_timestamp(segment["end"])
            
            transcript.append({
                "text": segment["text"].strip(),
                "start": segment["start"],
                "end": segment["end"],
                "timestamp": f"{start_time} - {end_time}",
                "timestamp_seconds": segment["start"]
            })
        
        print(f"Transcription completed with {len(transcript)} segments")
        return transcript
        
    except Exception as e:
        print(f"Error transcribing audio: {str(e)}")
        raise e

def segment_transcript(transcript, max_segment_length=5):
    """
    Segment transcript into logical sections based on content and pauses.
    
    Args:
        transcript (list): List of transcript segments
        max_segment_length (int): Maximum number of segments to combine
        
    Returns:
        list: List of combined transcript sections
    """
    try:
        # Initialize segmented transcript
        segmented = []
        current_segment = []
        current_text = ""
        
        for i, segment in enumerate(transcript):
            # Add current segment to the group
            current_segment.append(segment)
            current_text += " " + segment["text"]
            
            # Check if we should create a new segment based on:
            # 1. Reached max segment length
            # 2. Long pause between this and next segment (if not the last segment)
            # 3. End of transcript
            create_new_segment = False
            
            if len(current_segment) >= max_segment_length:
                create_new_segment = True
            elif i < len(transcript) - 1 and (transcript[i+1]["start"] - segment["end"]) > 1.5:
                # If there's a pause of more than 1.5 seconds
                create_new_segment = True
            elif i == len(transcript) - 1:
                # Last segment
                create_new_segment = True
                
            if create_new_segment and current_segment:
                # Create a combined segment
                start_time = current_segment[0]["start"]
                end_time = current_segment[-1]["end"]
                
                segmented.append({
                    "text": current_text.strip(),
                    "start": start_time,
                    "end": end_time,
                    "timestamp": f"{format_timestamp(start_time)} - {format_timestamp(end_time)}",
                    "timestamp_seconds": start_time,
                    "segments": current_segment.copy()
                })
                
                # Reset for next segment
                current_segment = []
                current_text = ""
        
        print(f"Transcript segmented into {len(segmented)} logical sections")
        return segmented
        
    except Exception as e:
        print(f"Error segmenting transcript: {str(e)}")
        raise e

def format_timestamp(seconds):
    """
    Format seconds into HH:MM:SS format.
    
    Args:
        seconds (float): Time in seconds
        
    Returns:
        str: Formatted time string
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    else:
        return f"{minutes:02d}:{seconds:02d}"