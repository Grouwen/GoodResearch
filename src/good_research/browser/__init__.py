"""Browser automation, XHR/Fetch interception, Vision long-image slicing, and CS chat."""

from good_research.browser.customer_service import (
    CustomerServiceResult,
    CustomerServiceTransport,
    is_ai_unable_to_answer,
    run_customer_service_flow,
)
from good_research.browser.session import BrowserManager, NetworkEvent, PageSnapshot, detect_platform
from good_research.browser.vision_slicer import (
    analyze_images_with_vision,
    download_images_with_httpx,
    slice_tall_image,
)

__all__ = [
    "BrowserManager",
    "CustomerServiceResult",
    "CustomerServiceTransport",
    "NetworkEvent",
    "PageSnapshot",
    "analyze_images_with_vision",
    "detect_platform",
    "download_images_with_httpx",
    "is_ai_unable_to_answer",
    "run_customer_service_flow",
    "slice_tall_image",
]
