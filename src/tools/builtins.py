from src.tools.builtin_tools import calculator_tool, datetime_tool, system_info_tool
from src.tools.registry import ToolRegistry


def create_registry(*, vision=None, personalization=None) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in (datetime_tool(), calculator_tool(), system_info_tool()):
        registry.register(tool)
    if vision is not None:
        from src.vision.tools import create_image_analyzer, create_screenshot_reader

        registry.register(create_image_analyzer(vision))
        registry.register(create_screenshot_reader(vision))
    if personalization is not None:
        from src.personalization.tools import create_personalization_tools

        for tool in create_personalization_tools(personalization):
            registry.register(tool)
    return registry
