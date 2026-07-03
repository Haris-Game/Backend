import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from groq import Groq  # Switched client SDK library to Groq
from dotenv import load_dotenv
import database

# Load variables out of your .env file
load_dotenv()

app = FastAPI(
    title="Core LLM Engine (Groq Edition)",
    description="FastAPI service serving as the brains for the AI application"
)

# Initialize the Groq Client safely using the environment variable
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    print("❌ ERROR: GROQ_API_KEY not found in your .env file!")

client = Groq(api_key=groq_api_key)

class ChatRequest(BaseModel):
    session_id: str
    message: str

@app.post("/chat")
async def process_chat(payload: ChatRequest):
    session_id = payload.session_id
    user_message = payload.message

    if not user_message.strip():
        raise HTTPException(status_code=400, detail="Message context cannot be blank.")

    try:
        # 1. Pull historical messages to maintain conversational memory
        history = database.get_chat_history(session_id)
        
        # 2. Structure the incoming message
        history.append({"role": "user", "content": user_message})
        
        # 3. Create core persona guidelines for your AI
        system_instruction = {
            "role": "system", 
            "content": "You are a brilliant, highly capable, and witty AI collaborator. Provide distinct, helpful, and insightful solutions."
        }
        
        # Merge system identity with chat memory
        full_conversation_stack = [system_instruction] + history

        # 4. Request generation from Groq using a strong, lightning-fast model
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",  # Blazing fast alternative to GPT-4o
            messages=full_conversation_stack,
            temperature=0.7
        )
        
        ai_response = response.choices[0].message.content

        # 5. Commit both incoming request and generated output to database long-term storage
        database.save_message(session_id, "user", user_message)
        database.save_message(session_id, "assistant", ai_response)

        # Returns keys to maintain flawless compatibility with your frontend configurations
        return {
            "status": "success", 
            "response": ai_response,
            "reply": ai_response 
        }

    except Exception as e:
        print(f"❌ Groq Engine Error Trace: {str(e)}")
        raise HTTPException(status_code=500, detail=f"LLM Engine Exception: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    # Boots up local web server hosting the engine on port 5000
    uvicorn.run(app, host="127.0.0.1", port=5000)