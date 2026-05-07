from typing import List, Dict, Tuple

def evaluate(
    code: str,
    trace: bool = False,
    max_steps: int = 100000,
    max_loop_iterations: int = 1000,
) -> Tuple[str, str]:
    """
    A lightweight BF interpreter with additional special tokens for detecting
    infinite loops and overcomplicated code, designed for training generative models
    on BF programs
    """
    # Code prepocessing
    code = cleanup(list(code))
    # Precompute matching BF brackets for fast loop jumps
    bracemap = buildbracemap(code)

    # Initial cell and pointers
    cells, codeptr, cellptr = [0], 0, 0
    res = [] # Output
    
    # Counters for detecting loops
    step_count = 0        # Step counter
    loop_iterations = {}  # Iter counter for each loop

    while codeptr < len(code):
        if trace:
            print(cells, cellptr)

        # Defense from overcomplicated code
        step_count += 1
        if step_count > max_steps:
            return "<Overcomplicated>", f"ERROR: Maximum steps ({max_steps}) exceeded"
        
        command = code[codeptr]

        # BF Loop detection
        if command == "[":
            loop_key = codeptr  # Unique cycle ID
            if loop_key not in loop_iterations:
                loop_iterations[loop_key] = 0
            loop_iterations[loop_key] += 1
            
            # Defense from infinite loop
            if loop_iterations[loop_key] > max_loop_iterations:
                return "<InfLoop>", f"ERROR: Infinite loop detected at position {codeptr}"

        if command == ">": # Move pointer right
            cellptr += 1
            if cellptr == len(cells): 
                cells.append(0)

        if command == "<": # Move pointer left
            cellptr = 0 if cellptr <= 0 else cellptr - 1

        if command == "+": # +1
            cells[cellptr] = cells[cellptr] + 1 if cells[cellptr] < 255 else 0

        if command == "-": # -1
            cells[cellptr] = cells[cellptr] - 1 if cells[cellptr] > 0 else 255

        if command == "[" and cells[cellptr] == 0: # Start of the looping code
            codeptr = bracemap[codeptr]
        if command == "]" and cells[cellptr] != 0: # End of the looping code
            codeptr = bracemap[codeptr]
            
            # Reset iter counter when finishing cycle code
            loop_end_key = bracemap[codeptr]  # Searching for the start of the cycle
            if loop_end_key in loop_iterations:
                loop_iterations[loop_end_key] = 0
        
        if command == ".": # Output
            res += [str(cells[cellptr])]
              
        codeptr += 1 # Next command
    
    return ' '.join(res), "Success"


def cleanup(code: List[str]) -> str:
  '''
  Small preproccesing function
  '''
  return ''.join(filter(lambda x: x in '.[]<>+-', code))


def buildbracemap(code: str) -> Dict[int, int]:
  '''
  Builds a bidirectional map between matching BF loop brackets,
  allowing constant-time jumps between '[' and ']'
  '''
  temp_bracestack, bracemap = [], {}

  for position, command in enumerate(code):
    if command == "[": temp_bracestack.append(position)
    if command == "]":
      start = temp_bracestack.pop()
      bracemap[start] = position
      bracemap[position] = start
  return bracemap
