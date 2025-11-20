import streamlit as st
import os
from dotenv import load_dotenv

# Import our custom modules
from video_processor import download_video_audio
from transcriber import transcribe_audio, segment_transcript
from frame_captioner import extract_frames, caption_frames
from embeddings import create_embeddings
from qa_system import VideoQASystem
from utils import generate_summary

# Load environment variables
load_dotenv()

# Set page configuration
st.set_page_config(page_title="AI Video Knowledge Assistant", layout="wide")

# Initialize session state variables if they don't exist
if 'video_url' not in st.session_state:
    st.session_state.video_url = ""
if 'transcript' not in st.session_state:
    st.session_state.transcript = None
if 'summary' not in st.session_state:
    st.session_state.summary = None
if 'qa_system' not in st.session_state:
    st.session_state.qa_system = None
if 'frame_captions' not in st.session_state:
    st.session_state.frame_captions = None

# App title and description
st.title("AI Video Knowledge Assistant")
st.markdown("""
    This application allows you to ask questions about YouTube videos. 
    Simply enter a YouTube URL, and the AI will process the video, 
    generate a summary, and answer your questions with timestamp references.
""")

# Input for YouTube URL
video_url = st.text_input("Enter YouTube URL", st.session_state.video_url)

# Process button
if st.button("Process Video") and video_url:
    st.session_state.video_url = video_url
    
    with st.spinner("Downloading video audio..."):
        audio_path = download_video_audio(video_url)
    
    with st.spinner("Transcribing audio..."):
        transcript = transcribe_audio(audio_path)
        st.session_state.transcript = transcript
    
    with st.spinner("Segmenting transcript..."):
        segmented_transcript = segment_transcript(transcript)
    
    with st.spinner("Extracting and captioning frames..."):
        frames = extract_frames(video_url)
        frame_captions = caption_frames(frames)
        st.session_state.frame_captions = frame_captions
    
    with st.spinner("Generating summary..."):
        summary = generate_summary(segmented_transcript, frame_captions)
        st.session_state.summary = summary
    
    with st.spinner("Creating embeddings and QA system..."):
        qa_system = VideoQASystem(segmented_transcript, frame_captions, summary)
        st.session_state.qa_system = qa_system
    
    st.success("Video processed successfully!")

# Display content only if video has been processed
if st.session_state.transcript and st.session_state.summary and st.session_state.qa_system:
    # Create tabs for different views
    tab1, tab2, tab3 = st.tabs(["Summary", "Q&A", "Transcript & Frames"])
    
    with tab1:
        st.header("Video Summary")
        st.write(st.session_state.summary)
    
    with tab2:
        st.header("Ask Questions About the Video")
        question = st.text_input("Enter your question")
        
        if st.button("Ask") and question:
            with st.spinner("Finding answer..."):
                answer, citations = st.session_state.qa_system.answer_question(question)
                
                st.subheader("Answer:")
                st.write(answer)
                
                if citations:
                    st.subheader("Citations:")
                    for citation in citations:
                        st.write(f"- {citation['text']} [Timestamp: {citation['timestamp']}]")
                        if st.button(f"Watch at {citation['timestamp']}", key=citation['timestamp']):
                            # Generate a YouTube URL with timestamp
                            timestamp_seconds = citation['timestamp_seconds']
                            youtube_time_url = f"{st.session_state.video_url}&t={int(timestamp_seconds)}"
                            st.markdown(f"[Open in YouTube]({youtube_time_url})")
    
    with tab3:
        col1, col2 = st.columns(2)
        
        with col1:
            st.header("Transcript with Timestamps")
            for segment in st.session_state.transcript:
                st.write(f"**[{segment['timestamp']}]** {segment['text']}")
        
        with col2:
            st.header("Frame Captions")
            for frame in st.session_state.frame_captions:
                st.image(frame['image'], caption=f"[{frame['timestamp']}] {frame['caption']}")

# Footer
st.markdown("---")
st.markdown("AI Video Knowledge Assistant | Created with Streamlit and OpenAI")