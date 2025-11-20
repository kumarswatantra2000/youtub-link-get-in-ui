# AI-Powered Video Knowledge Assistant

This application processes YouTube videos and enables users to ask questions about the content. It transcribes the video, generates a concise summary, and provides answers with citations and timestamps.

## Features

- Download video audio from YouTube
- Transcribe audio using Whisper ASR
- Extract and caption video frames
- Generate comprehensive video summaries
- Answer questions about video content with timestamp references
- User-friendly Streamlit interface

## System Architecture

The system consists of several components:

1. **Video Processor**: Downloads audio from YouTube videos
2. **Transcriber**: Transcribes audio and segments it into logical sections
3. **Frame Captioner**: Extracts frames from the video and generates captions
4. **Embeddings**: Creates vector embeddings for transcript segments and frame captions
5. **QA System**: Retrieves relevant content and generates answers to user questions
6. **Utils**: Provides utility functions like summary generation

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- FFmpeg installed on your system

### Installation

1. Clone this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. (Optional) Set up OpenAI API key for better performance:

```bash
# Create a .env file in the project root
echo "OPENAI_API_KEY=your_api_key_here" > .env
```

### Running the Application

```bash
streamlit run app.py
```

The application will be available at http://localhost:8501

## Usage

1. Enter a YouTube URL in the input field
2. Click "Process Video" to download, transcribe, and analyze the video
3. View the generated summary in the "Summary" tab
4. Ask questions about the video content in the "Q&A" tab
5. Browse the full transcript and frame captions in the "Transcript & Frames" tab

## How It Works

1. The system downloads the audio from the YouTube video
2. The audio is transcribed using Whisper ASR
3. The transcript is segmented into logical sections
4. Frames are extracted from the video and captioned
5. A summary is generated based on the transcript and frame captions
6. Vector embeddings are created for all content with timestamp metadata
7. When a user asks a question, the system:
   - Retrieves the most relevant segments using semantic search
   - Generates an answer based on the retrieved content
   - Provides citations with timestamps

## Limitations

- Processing long videos may take significant time
- Without an OpenAI API key, the system falls back to simpler methods for summarization and question answering
- Frame extraction and captioning require significant computational resources

## Future Improvements

- Add support for more video sources beyond YouTube
- Implement more efficient processing for longer videos
- Add support for multiple languages
- Improve the UI with more interactive features
- Add video chapter detection and topic segmentation