import os
import cv2
import numpy as np
import pytube
from transformers import pipeline
import torch
from PIL import Image
import tempfile

# Check if CUDA is available and set device accordingly
device = "cuda" if torch.cuda.is_available() else "cpu"

def extract_frames(youtube_url, frames_per_minute=2):
    """
    Extract frames from a YouTube video at regular intervals.
    
    Args:
        youtube_url (str): URL of the YouTube video
        frames_per_minute (int): Number of frames to extract per minute of video
        
    Returns:
        list: List of dictionaries containing frame data with timestamps
    """
    try:
        # Create output directory if it doesn't exist
        output_dir = os.path.join(os.getcwd(), "frames")
        os.makedirs(output_dir, exist_ok=True)
        
        # Download the video temporarily
        yt = pytube.YouTube(youtube_url)
        video_stream = yt.streams.filter(progressive=True, file_extension='mp4').order_by('resolution').desc().first()
        
        # Use a temporary file for the video
        with tempfile.NamedTemporaryFile(suffix='.mp4', delete=False) as temp_file:
            temp_video_path = temp_file.name
        
        print(f"Downloading video temporarily: {yt.title}")
        video_stream.download(output_path=os.path.dirname(temp_video_path), filename=os.path.basename(temp_video_path))
        
        # Open the video file
        cap = cv2.VideoCapture(temp_video_path)
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_seconds = total_frames / fps
        
        # Calculate frame extraction interval
        interval = int((fps * 60) / frames_per_minute)  # Extract N frames per minute
        
        frames = []
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Extract frames at regular intervals
            if frame_count % interval == 0:
                # Calculate timestamp
                current_second = frame_count / fps
                timestamp = format_timestamp(current_second)
                
                # Save frame as image
                frame_filename = os.path.join(output_dir, f"frame_{frame_count}.jpg")
                cv2.imwrite(frame_filename, frame)
                
                # Convert BGR to RGB for PIL
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(rgb_frame)
                
                frames.append({
                    "image": pil_image,
                    "path": frame_filename,
                    "timestamp": timestamp,
                    "timestamp_seconds": current_second
                })
                
                print(f"Extracted frame at {timestamp}")
                
            frame_count += 1
        
        # Release resources
        cap.release()
        os.remove(temp_video_path)  # Clean up the temporary video file
        
        print(f"Extracted {len(frames)} frames from video")
        return frames
        
    except Exception as e:
        print(f"Error extracting frames: {str(e)}")
        raise e

def caption_frames(frames):
    """
    Generate captions for video frames using a pre-trained image captioning model.
    
    Args:
        frames (list): List of frame dictionaries with image data
        
    Returns:
        list: List of frame dictionaries with added captions
    """
    try:
        print(f"Captioning {len(frames)} frames using image captioning model...")
        
        # Initialize the image captioning pipeline
        captioner = pipeline("image-to-text", model="Salesforce/blip-image-captioning-base", device=0 if device == "cuda" else -1)
        
        # Process each frame
        captioned_frames = []
        for frame in frames:
            # Generate caption
            caption_result = captioner(frame["image"])
            caption = caption_result[0]["generated_text"]
            
            # Add caption to frame data
            frame_with_caption = frame.copy()
            frame_with_caption["caption"] = caption
            captioned_frames.append(frame_with_caption)
            
            print(f"Captioned frame at {frame['timestamp']}: {caption}")
        
        print(f"Captioning completed for {len(captioned_frames)} frames")
        return captioned_frames
        
    except Exception as e:
        print(f"Error captioning frames: {str(e)}")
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