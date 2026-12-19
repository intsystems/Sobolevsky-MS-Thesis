import argparse
import json
import re
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
from openai import OpenAI

REPAIR_PROMPT_PATH = Path(__file__).resolve().parent / 'prompts' / 'repair_hierarchical_json.txt'

def load_paper_text(file_path: str) -> str:
    """
    Load the scientific paper text from a file.
    
    Args:
        file_path: Path to the paper text file
        
    Returns:
        str: Paper content
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"Paper file not found: {file_path}")
    except Exception as e:
        raise Exception(f"Error reading paper file: {e}")

def load_prompt_template(prompt_path: Union[str, Path]) -> str:
    """
    Load the hierarchical summary prompt template.
    
    Args:
        prompt_path: Path to the prompt file
        
    Returns:
        str: Prompt template
    """
    try:
        with open(prompt_path, 'r', encoding='utf-8') as file:
            return file.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    except Exception as e:
        raise Exception(f"Error reading prompt file: {e}")

def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from a YAML file.
    
    Args:
        config_path: Path to the YAML configuration file
        
    Returns:
        Dict[str, Any]: Configuration dictionary
    """
    try:
        with open(config_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
            return config
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML configuration: {e}")
    except Exception as e:
        raise Exception(f"Error reading configuration file: {e}")

def create_complete_prompt(prompt_template: str, paper_text: str) -> str:
    """
    Combine the prompt template with the paper text.
    
    Args:
        prompt_template: The hierarchical summary prompt
        paper_text: The scientific paper content
        
    Returns:
        str: Complete prompt for the LLM
    """
    return f"{prompt_template}\n\n{paper_text}"

def generate_hierarchical_summary(
    paper_text: str,
    prompt_template: str,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    model: str = "DeepSeek V3",
    temperature: float = 0.3,
    max_tokens: int = 4000
) -> Dict[str, Any]:
    """
    Generate a hierarchical summary using the specified LLM.
    
    Args:
        paper_text: The scientific paper content
        prompt_template: The prompt template for hierarchical summary
        api_key: OpenAI API key (leave None to use environment variable)
        api_base: Custom API base URL (leave None for default)
        model: Model name to use
        temperature: Sampling temperature (0-1)
        max_tokens: Maximum tokens in response
        
    Returns:
        Dict[str, Any]: Hierarchical summary as nested dictionary
    """
    # Initialize the client
    client_kwargs = {}
    if api_key:
        client_kwargs['api_key'] = api_key
    if api_base:
        client_kwargs['base_url'] = api_base
    
    client = OpenAI(**client_kwargs)
    
    # Create complete prompt
    complete_prompt = create_complete_prompt(prompt_template, paper_text)
    
    messages = [
        {"role": "system", "content": "You are an expert researcher creating hierarchical summaries of scientific papers."},
        {"role": "user", "content": complete_prompt}
    ]

    try:
        for attempt in range(2):
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )

            choice = response.choices[0]
            # Some reasoning models put their output in reasoning_content.
            summary_text = choice.message.content or getattr(choice.message, "reasoning_content", None)
            if not summary_text:
                raise ValueError(f"LLM returned empty content. finish_reason={choice.finish_reason!r}")

            try:
                return parse_summary_output(summary_text)
            except ValueError as e:
                if attempt == 1:
                    raise ValueError(f"JSON repair failed: {e}") from e

            print("Output JSON format incorrect, attempting repair...")
            repair_prompt = load_prompt_template(REPAIR_PROMPT_PATH)
            messages = [{"role": "user", "content": f"{repair_prompt.rstrip()}\n\n{summary_text}"}]
        
    except Exception as e:
        raise Exception(f"Error during LLM API call or parsing: {e}")

def parse_summary_output(llm_output: str) -> Dict[str, Any]:
    """
    Parse the LLM output to extract valid JSON.
    
    Args:
        llm_output: Raw output from the LLM
        
    Returns:
        Dict[str, Any]: Parsed hierarchical summary
        
    Raises:
        ValueError: If JSON parsing fails
    """
    # Try to extract JSON from the output
    # Remove markdown code blocks if present
    cleaned_output = re.sub(r'```json\s*', '', llm_output)
    cleaned_output = re.sub(r'```\s*', '', cleaned_output)
    
    # Find the first { and last } to extract JSON
    start_idx = cleaned_output.find('{')
    end_idx = cleaned_output.rfind('}')
    
    if start_idx == -1 or end_idx == -1:
        raise ValueError("No valid JSON object found in LLM output")
    
    json_str = cleaned_output[start_idx:end_idx + 1]
    
    try:
        # Parse JSON
        summary_dict = json.loads(json_str)
        
        # Validate structure (should be nested dicts with empty dicts as leaves)
        validate_hierarchical_structure(summary_dict)
        
        return summary_dict
        
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON: {e}\nOutput snippet: {json_str[:500]}")

def validate_hierarchical_structure(data: Dict[str, Any]) -> None:
    """
    Validate that the parsed structure follows the required format.
    
    Args:
        data: The parsed JSON data
        
    Raises:
        ValueError: If structure is invalid
    """
    if not isinstance(data, dict):
        raise ValueError("Root must be a dictionary")
    
    for key, value in data.items():
        if not isinstance(key, str):
            raise ValueError(f"Node key must be string, got {type(key)}")
        
        if not isinstance(value, dict):
            raise ValueError(f"Node value must be dict or empty dict, got {type(value)}")
        
        # Recursively validate children
        if value:  # Non-empty dict means internal node
            validate_hierarchical_structure(value)
        # Empty dict is allowed for leaf nodes

def save_summary_to_file(summary: Dict[str, Any], output_path: str) -> None:
    """
    Save the hierarchical summary to a JSON file.
    
    Args:
        summary: Hierarchical summary dictionary
        output_path: Path to save the JSON file
    """
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"Summary saved to {output_path}")
    except Exception as e:
        raise Exception(f"Error saving summary to file: {e}")

def print_hierarchical_summary(summary: Dict[str, Any], indent: int = 0) -> None:
    """
    Pretty print the hierarchical summary.
    
    Args:
        summary: Hierarchical summary dictionary
        indent: Current indentation level
    """
    prefix = "  " * indent
    
    for node_text, children in summary.items():
        print(f"{prefix}- {node_text}")
        if children:
            print_hierarchical_summary(children, indent + 1)

def merge_config_with_args(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """
    Merge YAML config with command-line arguments.
    Command-line arguments take precedence over config file values.
    
    Args:
        config: Configuration from YAML file
        args: Parsed command-line arguments
        
    Returns:
        Dict[str, Any]: Merged configuration
    """
    merged = config.copy()
    
    # Override with command-line arguments if provided
    if args.model:
        merged['model'] = args.model
    if args.prompt:
        merged['prompt'] = args.prompt
    if args.api_key:
        merged['api_key'] = args.api_key
    if args.api_base:
        merged['api_base'] = args.api_base
    if args.temperature is not None:
        merged['temperature'] = args.temperature
    if args.max_tokens is not None:
        merged['max_tokens'] = args.max_tokens
    
    # These are only from CLI, never from config
    merged['input'] = args.input
    merged['output'] = args.output
    merged['quiet'] = args.quiet
    
    return merged

def main():
    """
    Main function to orchestrate the hierarchical summary generation with YAML configuration.
    """
    # Set up argument parser
    parser = argparse.ArgumentParser(
        description='Generate hierarchical summaries of scientific papers using LLM with YAML configuration',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use configuration from YAML file
  python hierarchical_summary.py --config config.yaml --input paper.txt --output summary.json
  
  # Override specific settings from command line
  python hierarchical_summary.py --config config.yaml --input paper.txt --output summary.json --model "gpt-4" --temperature 0.5
  
  # Use default config.yaml
  python hierarchical_summary.py --input paper.txt --output summary.json
        """
    )
    
    # Required CLI arguments (not in YAML)
    parser.add_argument(
        '-i', '--input',
        type=str,
        required=True,
        help='Path to the input paper text file'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        required=True,
        help='Path to save the hierarchical summary JSON file'
    )
    
    # Configuration file argument (optional)
    parser.add_argument(
        '-c', '--config',
        type=str,
        default='config.yaml',
        help='Path to YAML configuration file (default: config.yaml)'
    )
    
    # Command-line override arguments (optional)
    parser.add_argument(
        '-m', '--model',
        type=str,
        help='Model name to use (overrides config file)'
    )
    
    parser.add_argument(
        '-p', '--prompt',
        type=str,
        help='Path to the prompt template file (overrides config file)'
    )
    
    parser.add_argument(
        '--api-key',
        type=str,
        help='OpenAI API key (overrides config file)'
    )
    
    parser.add_argument(
        '--api-base',
        type=str,
        help='Custom API base URL (overrides config file)'
    )
    
    parser.add_argument(
        '--temperature',
        type=float,
        help='Sampling temperature (0-1, overrides config file)'
    )
    
    parser.add_argument(
        '--max-tokens',
        type=int,
        help='Maximum tokens in response (overrides config file)'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress printing the summary to console'
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    try:
        # Load configuration from YAML file
        config = load_config(args.config)
        
        # Merge with command-line arguments (CLI takes precedence)
        merged_config = merge_config_with_args(config, args)
        
        # Validate required fields
        if 'model' not in merged_config or not merged_config['model']:
            raise ValueError("Model name is required. Provide it in YAML file or via --model CLI argument.")
        
        # Extract configuration
        model = merged_config['model']
        input_file = merged_config['input']
        output_file = merged_config['output']
        prompt_file = merged_config.get('prompt', 'prompts/hierarchical_single.txt')
        api_key = merged_config.get('api_key', None)
        api_base = merged_config.get('api_base', None)
        temperature = merged_config.get('temperature', 0.3)
        max_tokens = merged_config.get('max_tokens', 4000)
        quiet = merged_config.get('quiet', False)
        
        # Step 1: Load inputs
        if not quiet:
            # print(f"Loading configuration from: {args.config}")
            print(f"Loading paper text from: {input_file}")
        paper_text = load_paper_text(input_file)
        
        # if not quiet:
        #     print(f"Loading prompt template from: {prompt_file}")
        prompt_template = load_prompt_template(prompt_file)
        
        # Step 2: Generate hierarchical summary
        if not quiet:
            print(f"Generating hierarchical summary with model: {model}")
            # print(f"Temperature: {temperature}, Max tokens: {max_tokens}")
        
        summary = generate_hierarchical_summary(
            paper_text=paper_text,
            prompt_template=prompt_template,
            api_key=api_key,
            api_base=api_base,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        # Step 3: Output handling
        # if not quiet:
        #     print("\n" + "=" * 50)
        #     print("Generated Hierarchical Summary:")
        #     print("=" * 50)
        #     print_hierarchical_summary(summary)
        #     print("=" * 50)
        
        # Save to file
        save_summary_to_file(summary, output_file)
        
        if not quiet:
            print(f"✅ Summary generation complete!\n")
            # print(f"   JSON saved to: {output_file}")
        
        # Return summary for potential programmatic use
        return summary
        
    except FileNotFoundError as e:
        print(f"❌ File error: {e}")
        return None
    except ValueError as e:
        print(f"❌ Configuration error: {e}")
        return None
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return None

if __name__ == "__main__":
    main()
