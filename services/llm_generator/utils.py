import re

def clean_response(response):
    """Clean the LLM response by detecting and extracting the actual Nix code"""
    if not response:
        return ""
    
    # Strip all leading/trailing whitespace including newlines
    cleaned = response.strip()
    
    if not cleaned:
        return ""
    
    # Remove common LLM prefixes/explanations (case-insensitive)
    prefixes_to_remove = [
        "here's the configuration:",
        "here is the configuration:",
        "configuration:",
        "raw response:",
        "llm response:",
        "```nix",
        "```",
        "nix configuration:",
        "nixos configuration:",
    ]
    
    cleaned_lower = cleaned.lower()
    for prefix in prefixes_to_remove:
        if cleaned_lower.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
            cleaned_lower = cleaned.lower()
    
    # Remove trailing markdown code blocks
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()
    
    # Split into lines and clean each line
    lines = cleaned.split('\n')
    
    # Remove empty lines at start and end
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    
    if not lines:
        return ""
    
    # Clean up trailing whitespace on each line
    lines = [line.rstrip() for line in lines]
    
    # Remove any remaining empty lines at boundaries
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    
    if not lines:
        return ""
    
    # Rejoin lines
    cleaned = '\n'.join(lines)
    
    # Case 1: Already a complete attribute set starting with { and ending with }
    if cleaned.startswith('{') and cleaned.rstrip().endswith('}'):
        open_braces = cleaned.count('{')
        close_braces = cleaned.count('}')
        if open_braces == close_braces:
            return cleaned
    
    # Case 2: Single simple attribute assignment
    # Pattern: word.word... = value;
    # This needs to be wrapped for merging to work properly
    single_line = ' '.join(line.strip() for line in lines if line.strip())
    simple_attr_pattern = r'^[a-zA-Z_][a-zA-Z0-9_.-]*\s*=\s*.+;?\s*$'
    
    if re.match(simple_attr_pattern, single_line):
        # Ensure it ends with semicolon
        if not single_line.endswith(';'):
            single_line += ';'
        
        # Check if it's truly a simple assignment (no nested blocks)
        # Count braces to determine if it's a block assignment
        open_braces = single_line.count('{')
        close_braces = single_line.count('}')
        
        if open_braces == 0:
            # Simple value assignment like: services.openssh.enable = true;
            # Wrap it in braces for proper merging
            return '{\n  ' + single_line + '\n}'
        elif open_braces == close_braces:
            # Block assignment like: programs.git = { enable = true; };
            # Already complete, just return it wrapped
            return '{\n  ' + single_line + '\n}'
    
    # Case 3: Multiple attribute assignments
    # Check if all non-empty, non-comment lines are attribute assignments
    all_attrs = True
    
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith('#'):
            continue
        
        if '=' not in stripped:
            all_attrs = False
            break
        
        before_equals = stripped.split('=')[0].strip()
        if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_.-]*$', before_equals):
            all_attrs = False
            break
    
    if all_attrs:
        # Ensure each line ends with semicolon
        fixed_lines = []
        for line in lines:
            stripped = line.strip()
            if stripped:
                if not stripped.startswith('#') and '=' in stripped and not stripped.endswith(';'):
                    stripped += ';'
                fixed_lines.append('  ' + stripped)
        
        # Wrap multiple attributes in braces
        return '{\n' + '\n'.join(fixed_lines) + '\n}'
    
    # Case 4: Already looks like a complete configuration but missing outer braces
    # Check if it contains Nix attributes
    has_nix_attrs = bool(re.search(r'[a-zA-Z_][a-zA-Z0-9_.-]*\s*=', cleaned))
    
    if has_nix_attrs and not cleaned.startswith('{'):
        # Wrap in braces with proper indentation
        indented_lines = ['  ' + line if line.strip() else line for line in lines]
        return '{\n' + '\n'.join(indented_lines) + '\n}'
    
    # Case 5: Already properly formatted or complex structure
    return cleaned
