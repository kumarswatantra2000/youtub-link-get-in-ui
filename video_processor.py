import os
import time
import subprocess
import yt_dlp

def download_video_audio(youtube_url):
    """
    Download audio from a YouTube video using yt-dlp.
    
    Args:
        youtube_url (str): URL of the YouTube video
        
    Returns:
        str: Path to the downloaded audio file
    """
    # Create output directory if it doesn't exist
    output_dir = os.path.join(os.getcwd(), "downloads")
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Extract video ID for filename
        video_id = youtube_url.split('v=')[-1].split('&')[0] if 'v=' in youtube_url else youtube_url.split('/')[-1].split('?')[0]
        temp_filename = f"youtube_video_{video_id}"
        
        # Set up yt-dlp options to directly download as WAV
        # This avoids the need for ffmpeg conversion later
        ydl_opts = {
            'format': 'bestaudio/best',
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'wav',
                'preferredquality': '192',
            }],
            'postprocessor_args': [
                '-ar', '16000',
                '-ac', '1',
            ],
            'outtmpl': os.path.join(output_dir, f"{temp_filename}"),
            'noplaylist': True,
            'quiet': False,
            'no_warnings': False,
        }
        
        # Download the audio directly as WAV
        print(f"Downloading audio from YouTube video: {youtube_url}")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=True)
            
            # The file will be saved with .wav extension due to the postprocessor
            wav_file = os.path.join(output_dir, f"{temp_filename}.wav")
            
            # Get the actual title if available and rename the file
            if info.get('title'):
                safe_title = "".join([c for c in info['title'] if c.isalpha() or c.isdigit() or c==' ']).rstrip()
                if safe_title:
                    new_wav_file = os.path.join(output_dir, f"{safe_title}.wav")
                    if os.path.exists(wav_file) and wav_file != new_wav_file:
                        os.rename(wav_file, new_wav_file)
                        wav_file = new_wav_file
        
        print(f"Audio downloaded and converted successfully: {wav_file}")
        return wav_file
        
    except Exception as e:
        print(f"Error downloading video: {str(e)}")
        raise Exception(f"Failed to download video: {str(e)}")

def get_video_metadata(youtube_url):
    """
    Get metadata for a YouTube video using yt-dlp.
    
    Args:
        youtube_url (str): URL of the YouTube video
        
    Returns:
        dict: Dictionary containing video metadata
    """
    try:
        # Set up yt-dlp options for metadata only
        ydl_opts = {
            'format': 'bestaudio/best',
            'noplaylist': True,
            'quiet': True,
            'no_warnings': True,
            'skip_download': True,  # Don't download, just get info
        }
        
        # Extract metadata
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=False)
            
            metadata = {
                'title': info.get('title', 'Unknown'),
                'author': info.get('uploader', 'Unknown'),
                'length_seconds': info.get('duration', 0),
                'views': info.get('view_count', 0),
                'publish_date': info.get('upload_date', 'Unknown'),
            }
            
            return metadata
            
    except Exception as e:
        print(f"Error getting video metadata: {str(e)}")
        return {
            'title': 'Unknown',
            'author': 'Unknown',
            'length_seconds': 0,
            'views': 0,
            'publish_date': 'Unknown',
        }