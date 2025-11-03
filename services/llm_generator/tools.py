WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for information about NixOS packages, configurations, options, or any other NixOS-related information. Use this when you need up-to-date information or when the user's request requires knowledge beyond your training data.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to look up information about NixOS packages, options, or configurations"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of search results to return (default: 3)",
                    "default": 3
                }
            },
            "required": ["query"]
        }
    }
}
