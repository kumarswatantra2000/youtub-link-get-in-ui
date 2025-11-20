import os
import openai

def generate_summary(transcript_segments, frame_captions=None, max_segments=10):
    """
    Generate a summary of the video content based on transcript and frame captions.
    
    Args:
        transcript_segments (list): List of transcript segment dictionaries
        frame_captions (list, optional): List of frame caption dictionaries
        max_segments (int): Maximum number of segments to include in the summary generation
        
    Returns:
        str: Generated summary
    """
    try:
        # Prepare content for summarization
        if len(transcript_segments) > max_segments:
            # Sample segments evenly throughout the video
            step = len(transcript_segments) // max_segments
            sampled_segments = [transcript_segments[i] for i in range(0, len(transcript_segments), step)][:max_segments]
        else:
            sampled_segments = transcript_segments
        
        # Combine transcript text
        transcript_text = "\n\n".join([f"[{segment['timestamp']}] {segment['text']}" for segment in sampled_segments])
        
        # Add frame captions if available
        frame_text = ""
        if frame_captions and len(frame_captions) > 0:
            if len(frame_captions) > max_segments:
                # Sample frames evenly
                step = len(frame_captions) // max_segments
                sampled_frames = [frame_captions[i] for i in range(0, len(frame_captions), step)][:max_segments]
            else:
                sampled_frames = frame_captions
                
            frame_text = "\n\n".join([f"[{frame['timestamp']}] {frame['caption']}" for frame in sampled_frames])
        
        # Generate summary using OpenAI if available, otherwise use a simple approach
        if os.environ.get("OPENAI_API_KEY"):
            summary = generate_summary_openai(transcript_text, frame_text)
        else:
            summary = generate_summary_local(transcript_text, frame_text)
        
        return summary
        
    except Exception as e:
        print(f"Error generating summary: {str(e)}")
        return "Error generating summary. Please try again."

def generate_summary_openai(transcript_text, frame_text=""):
    """
    Generate a summary using OpenAI's API.
    
    Args:
        transcript_text (str): Transcript text with timestamps
        frame_text (str): Frame caption text with timestamps
        
    Returns:
        str: Generated summary
    """
    try:
        # Initialize OpenAI client
        client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        
        # Prepare the prompt
        prompt = """Generate a comprehensive summary of the following video content. 
        The summary should cover the main themes, key points, and important details.
        Structure the summary with clear sections and bullet points where appropriate.
        
        TRANSCRIPT CONTENT:
        {transcript_text}
        """
        
        if frame_text:
            prompt += """
            
            VISUAL CONTENT (FRAME CAPTIONS):
            {frame_text}
            """
        
        prompt = prompt.format(transcript_text=transcript_text, frame_text=frame_text)
        
        # Generate completion
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",  # or gpt-4 if available
            messages=[
                {"role": "system", "content": "You are a helpful assistant that generates concise but comprehensive video summaries."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=1000,
            temperature=0.3
        )
        
        # Extract and return the summary
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"Error generating summary with OpenAI: {str(e)}")
        return generate_summary_local(transcript_text, frame_text)  # Fallback to local

def generate_summary_local(transcript_text, frame_text=""):
    """
    Generate a simple summary locally (fallback when OpenAI is not available).
    
    Args:
        transcript_text (str): Transcript text with timestamps
        frame_text (str): Frame caption text with timestamps
        
    Returns:
        str: Generated summary
    """
    # This is a simple fallback when OpenAI is not available
    # In a real implementation, you might want to use a local language model
    
    # Extract the first few lines and last few lines as a simple summary
    lines = transcript_text.split("\n\n")
    
    intro_lines = lines[:min(3, len(lines))]
    conclusion_lines = lines[max(0, len(lines)-3):] if len(lines) > 6 else []
    
    summary_parts = ["# Video Summary"]
    
    # Add introduction
    summary_parts.append("## Introduction")
    summary_parts.append("\n".join(intro_lines))
    
    # Add main content placeholder
    summary_parts.append("## Main Content")
    summary_parts.append("The video discusses various topics as transcribed above.")
    
    # Add conclusion if available
    if conclusion_lines:
        summary_parts.append("## Conclusion")
        summary_parts.append("\n".join(conclusion_lines))
    
    # Add note about visual content if available
    if frame_text:
        summary_parts.append("## Visual Content")
        frame_lines = frame_text.split("\n\n")[:3]  # Just include a few frames
        summary_parts.append("\n".join(frame_lines))
        summary_parts.append("*Additional visual content available throughout the video.*")
    
    # Add disclaimer
    summary_parts.append("\n*Note: This is an automatically generated summary and may not capture all nuances of the video content.*")
    
    return "\n\n".join(summary_parts)