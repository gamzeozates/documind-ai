
import os

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

DEFAULT_MODEL_NAME = "gemini-3.5-flash-lite"

load_dotenv()


class LLMUnavailableError(RuntimeError):
    """Raised when the Gemini service is temporarily unavailable."""


class LLMService:
    """Generate text using the Gemini API."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        api_key: str | None = None,
    ) -> None:
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")

        if not resolved_key or not resolved_key.strip():
            raise ValueError(
                "GEMINI_API_KEY is not configured"
            )

        self.model_name = model_name

        self.client = genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(
                timeout=20000,
                retry_options=types.HttpRetryOptions(
                    attempts=3,
                    initial_delay=1.0,
                    max_delay=3.0,
                    http_status_codes=[
                        429,
                        500,
                        502,
                        503,
                        504,
                    ],
                ),
            ),
        )

    def generate(self, prompt: str) -> str:
        """Generate a text response from a prompt."""

        if not prompt.strip():
            raise ValueError("Prompt must not be empty")

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
            )

        except errors.ServerError as exc:
            if exc.code in (500, 502, 503, 504):
                raise LLMUnavailableError(
                    "Gemini servisi şu anda kullanılamıyor. "
                    "Lütfen daha sonra tekrar deneyin."
                ) from exc

            raise

        except errors.ClientError as exc:
            if exc.code == 429:
                raise LLMUnavailableError(
                    "Gemini istek sınırına ulaşıldı. "
                    "Lütfen daha sonra tekrar deneyin."
                ) from exc

            raise

        answer = response.text

        if not answer or not answer.strip():
            raise RuntimeError(
                "LLM returned an empty response"
            )

        return answer.strip()

    def close(self) -> None:
        """Release API client resources."""

        self.client.close()
