"""
QA Agent - Test and Verification.

Runs tests and linting after code changes:
- Execute pytest/unittest
- Run linters (ruff, flake8, etc.)
- Parse error logs
- Generate fix suggestions
"""

from dataclasses import dataclass, field
from typing import List, Optional, Any, Dict
from pathlib import Path
import subprocess
import sys
import re

sys.path.insert(0, str(Path(__file__).parent.parent))
from agents.base import BaseAgent


@dataclass
class TestResult:
    """Result of a single test."""
    test_name: str
    passed: bool
    duration: float = 0.0
    error_message: Optional[str] = None
    stack_trace: Optional[str] = None
    file_path: Optional[str] = None
    line_number: Optional[int] = None


@dataclass
class LintError:
    """A lint error."""
    file_path: str
    line: int
    column: int
    rule: str
    message: str
    severity: str = "error"  # error, warning, info


@dataclass
class QAResult:
    """Result from QA Agent."""
    passed: bool
    test_results: List[TestResult]
    lint_errors: List[LintError]
    suggestions: List[str]
    summary: str
    raw_output: str = ""
    
    @property
    def failed_tests(self) -> List[TestResult]:
        return [t for t in self.test_results if not t.passed]
    
    @property
    def error_count(self) -> int:
        return len([e for e in self.lint_errors if e.severity == 'error'])
    
    @property
    def warning_count(self) -> int:
        return len([e for e in self.lint_errors if e.severity == 'warning'])
    
    def to_context(self) -> str:
        """Convert to context string for retry."""
        status = "PASSED ✅" if self.passed else "FAILED ❌"
        parts = [
            f"## QA Result: {status}",
            "",
            self.summary,
        ]
        
        if self.failed_tests:
            parts.append("")
            parts.append("### Failed Tests")
            for t in self.failed_tests[:10]:
                parts.append(f"- **{t.test_name}**")
                if t.error_message:
                    parts.append(f"  Error: {t.error_message}")
                if t.file_path and t.line_number:
                    parts.append(f"  Location: `{t.file_path}:{t.line_number}`")
        
        if self.lint_errors:
            parts.append("")
            parts.append(f"### Lint Errors ({self.error_count} errors, {self.warning_count} warnings)")
            for e in self.lint_errors[:15]:
                icon = "❌" if e.severity == "error" else "⚠️"
                parts.append(f"- {icon} `{e.file_path}:{e.line}` [{e.rule}] {e.message}")
        
        if self.suggestions:
            parts.append("")
            parts.append("### Suggestions")
            for s in self.suggestions:
                parts.append(f"- 💡 {s}")
        
        return "\n".join(parts)


QA_SYSTEM_PROMPT = """You are a QA Agent specialized in code quality and testing.

Given test results and lint errors, analyze:
1. What went wrong
2. Root cause of failures
3. Specific fixes needed
4. Priority of issues

For each issue, suggest a concrete fix.
Be specific about file paths, line numbers, and exact changes needed.
"""


class QAAgent(BaseAgent):
    """
    QA Agent for testing and verification.
    
    Runs after Engineer changes to:
    - Execute tests (pytest)
    - Run linters (ruff, flake8)
    - Generate fix suggestions
    - Provide feedback loop to Engineer
    
    Example:
        qa = QAAgent(facade=facade, shared=shared)
        
        # Run all checks
        result = qa.run()
        
        if not result.passed:
            # Get suggestions for fixes
            print(result.to_context())
    """
    
    def __init__(
        self,
        facade: Any = None,
        shared: Any = None,
        llm: Any = None,
        verbose: bool = True,
        test_command: str = "pytest",
        lint_command: str = "ruff check",
        working_dir: Optional[str] = None
    ):
        super().__init__(
            name="qa",
            facade=facade,
            shared=shared,
            llm=llm,
            verbose=verbose
        )
        self.test_command = test_command
        self.lint_command = lint_command
        self.working_dir = working_dir or (
            str(facade.codebase_path) if facade else "."
        )
    
    def run(
        self,
        run_tests: bool = True,
        run_lint: bool = True,
        files_to_check: Optional[List[str]] = None
    ) -> QAResult:
        """
        Run QA checks.
        
        Args:
            run_tests: Run pytest/unittest
            run_lint: Run linter
            files_to_check: Specific files to check (default: all changed)
            
        Returns:
            QAResult with test results, lint errors, and suggestions
        """
        self.log("Starting QA checks...")
        
        test_results = []
        lint_errors = []
        raw_output = []
        
        # Get files from shared context if not provided
        if files_to_check is None and self.shared:
            changes = self.shared.get_code_changes()
            files_to_check = [c.file_path for c in changes if hasattr(c, 'file_path')]
        
        # Run tests
        if run_tests:
            self.log("Running tests...")
            test_results, test_output = self._run_tests(files_to_check)
            raw_output.append(f"=== TEST OUTPUT ===\n{test_output}")
        
        # Run linter
        if run_lint:
            self.log("Running linter...")
            lint_errors, lint_output = self._run_linter(files_to_check)
            raw_output.append(f"=== LINT OUTPUT ===\n{lint_output}")
        
        # Determine pass/fail
        tests_passed = all(t.passed for t in test_results) if test_results else True
        lint_passed = len([e for e in lint_errors if e.severity == 'error']) == 0
        passed = tests_passed and lint_passed
        
        # Generate summary
        summary = self._generate_summary(test_results, lint_errors, passed)
        
        # Get suggestions if failed
        suggestions = []
        if not passed:
            suggestions = self._generate_suggestions(test_results, lint_errors)
        
        result = QAResult(
            passed=passed,
            test_results=test_results,
            lint_errors=lint_errors,
            suggestions=suggestions,
            summary=summary,
            raw_output="\n\n".join(raw_output)
        )
        
        # Store in shared context
        if self.shared:
            self.shared.set_qa_result(result)
        
        self.log(f"QA complete: {'PASSED' if passed else 'FAILED'}")
        
        return result
    
    def _run_tests(
        self,
        files: Optional[List[str]] = None
    ) -> tuple[List[TestResult], str]:
        """Run tests and parse results."""
        results = []
        
        # Build command
        cmd = self.test_command.split()
        if files:
            # Filter to test files only
            test_files = [f for f in files if 'test' in f.lower()]
            if test_files:
                cmd.extend(test_files[:5])  # Limit
        
        cmd.extend(['-v', '--tb=short'])  # Verbose, short traceback
        
        try:
            process = subprocess.run(
                cmd,
                cwd=self.working_dir,
                capture_output=True,
                text=True,
                timeout=120
            )
            output = process.stdout + process.stderr
            
            # Parse pytest output
            results = self._parse_pytest_output(output)
            
            return results, output
            
        except subprocess.TimeoutExpired:
            return [TestResult(
                test_name="pytest",
                passed=False,
                error_message="Test execution timed out"
            )], "Timeout"
            
        except FileNotFoundError:
            self.log(f"Test command not found: {self.test_command}")
            return [], f"Command not found: {self.test_command}"
        
        except Exception as e:
            return [TestResult(
                test_name="pytest",
                passed=False,
                error_message=str(e)
            )], str(e)
    
    def _parse_pytest_output(self, output: str) -> List[TestResult]:
        """Parse pytest output to TestResults."""
        results = []
        
        # Pattern: test_file.py::test_name PASSED/FAILED
        pattern = r'(\S+::test_\w+)\s+(PASSED|FAILED|ERROR)'
        matches = re.findall(pattern, output)
        
        for test_name, status in matches:
            results.append(TestResult(
                test_name=test_name,
                passed=(status == "PASSED")
            ))
        
        # Parse failure details
        if "FAILURES" in output:
            # Extract failure blocks
            failure_blocks = re.split(r'_{5,}\s+(?=\S+::)', output)
            for block in failure_blocks[1:]:  # Skip header
                if '::' in block:
                    lines = block.split('\n')
                    test_name = lines[0].strip().rstrip('_')
                    error_msg = ""
                    
                    # Find assertion error
                    for line in lines:
                        if 'AssertionError' in line or 'Error' in line:
                            error_msg = line.strip()
                            break
                    
                    # Update result with error
                    for r in results:
                        if r.test_name.endswith(test_name.split('::')[-1]):
                            r.error_message = error_msg
                            r.stack_trace = block[:500]
                            break
        
        return results
    
    def _run_linter(
        self,
        files: Optional[List[str]] = None
    ) -> tuple[List[LintError], str]:
        """Run linter and parse results."""
        errors = []
        
        # Build command
        cmd = self.lint_command.split()
        if files:
            py_files = [f for f in files if f.endswith('.py')]
            if py_files:
                cmd.extend(py_files[:10])  # Limit
            else:
                cmd.append('.')  # Check all
        else:
            cmd.append('.')
        
        try:
            process = subprocess.run(
                cmd,
                cwd=self.working_dir,
                capture_output=True,
                text=True,
                timeout=60
            )
            output = process.stdout + process.stderr
            
            # Parse based on linter
            if 'ruff' in self.lint_command:
                errors = self._parse_ruff_output(output)
            else:
                errors = self._parse_generic_lint_output(output)
            
            return errors, output
            
        except FileNotFoundError:
            self.log(f"Lint command not found: {self.lint_command}")
            return [], f"Command not found: {self.lint_command}"
            
        except Exception as e:
            return [], str(e)
    
    def _parse_ruff_output(self, output: str) -> List[LintError]:
        """Parse ruff output to LintErrors."""
        errors = []
        
        # Pattern: file.py:10:5: E501 Line too long
        pattern = r'([^:]+):(\d+):(\d+):\s+(\w+)\s+(.+)'
        
        for line in output.split('\n'):
            match = re.match(pattern, line.strip())
            if match:
                file_path, line_num, col, rule, message = match.groups()
                
                severity = "error"
                if rule.startswith('W') or 'warning' in message.lower():
                    severity = "warning"
                
                errors.append(LintError(
                    file_path=file_path,
                    line=int(line_num),
                    column=int(col),
                    rule=rule,
                    message=message,
                    severity=severity
                ))
        
        return errors
    
    def _parse_generic_lint_output(self, output: str) -> List[LintError]:
        """Parse generic linter output."""
        errors = []
        
        # Common pattern: file:line:col: message
        pattern = r'([^:]+):(\d+):?(\d*):?\s*(.+)'
        
        for line in output.split('\n'):
            match = re.match(pattern, line.strip())
            if match:
                file_path, line_num, col, message = match.groups()
                errors.append(LintError(
                    file_path=file_path,
                    line=int(line_num),
                    column=int(col) if col else 0,
                    rule="lint",
                    message=message,
                    severity="warning"
                ))
        
        return errors
    
    def _generate_summary(
        self,
        test_results: List[TestResult],
        lint_errors: List[LintError],
        passed: bool
    ) -> str:
        """Generate summary of QA results."""
        parts = []
        
        if test_results:
            passed_count = sum(1 for t in test_results if t.passed)
            total = len(test_results)
            parts.append(f"Tests: {passed_count}/{total} passed")
        
        if lint_errors:
            error_count = sum(1 for e in lint_errors if e.severity == 'error')
            warning_count = sum(1 for e in lint_errors if e.severity == 'warning')
            parts.append(f"Lint: {error_count} errors, {warning_count} warnings")
        
        status = "All checks passed!" if passed else "Issues found that need attention."
        parts.append(status)
        
        return " | ".join(parts)
    
    def _generate_suggestions(
        self,
        test_results: List[TestResult],
        lint_errors: List[LintError]
    ) -> List[str]:
        """Generate fix suggestions using LLM with impact analysis."""
        if not self.llm:
            raise RuntimeError(
                "QA Agent requires LLM for generating suggestions.\n"
                "Ensure LLM is properly configured."
            )
        
        if not self.facade:
            raise RuntimeError(
                "QA Agent requires ContextOSFacade.\n"
                "Run: python scripts/prepare_context.py <path_to_codebase>"
            )
        
        if not hasattr(self.facade, 'find_callers'):
            raise RuntimeError(
                "QA Agent requires find_callers method for impact analysis.\n"
                "Ensure Context-OS graph is properly initialized."
            )
        
        # Build context
        issues = []
        impact_context = ""
        
        # Add impact analysis for failed tests using Context-OS
        failed_functions = set()
        for t in test_results:
            if not t.passed and t.test_name:
                # Extract function name from test path
                func_name = t.test_name.split("::")[-1]
                failed_functions.add(func_name)
        
        # Find who calls the failed functions for impact analysis
        impact_parts = []
        for func in list(failed_functions)[:3]:  # Limit
            callers = self.facade.find_callers(func)
            if callers:
                caller_names = [c.name for c in callers[:5] if hasattr(c, 'name')]
                if caller_names:
                    impact_parts.append(f"- {func} is called by: {', '.join(caller_names)}")
        
        if impact_parts:
            impact_context = "### Impact Analysis\n" + "\n".join(impact_parts)
        
        for t in test_results:
            if not t.passed:
                issues.append(f"TEST FAILED: {t.test_name}")
                if t.error_message:
                    issues.append(f"  Error: {t.error_message}")
                if t.stack_trace:
                    issues.append(f"  Trace: {t.stack_trace[:300]}")
        
        for e in lint_errors[:10]:
            issues.append(f"LINT: {e.file_path}:{e.line} [{e.rule}] {e.message}")
        
        if not issues:
            return []
        
        prompt = f"""{QA_SYSTEM_PROMPT}

## Issues Found
{chr(10).join(issues)}

{impact_context}

For each issue, provide a specific suggestion to fix it.
Format: One suggestion per line, starting with the file and action needed.
Be concise but specific.
"""
        
        try:
            response = self.generate(prompt, max_tokens=1000)
            return [s.strip() for s in response.split('\n') if s.strip() and not s.startswith('#')]
        except Exception:
            return self._generate_basic_suggestions(test_results, lint_errors)
    
    def _generate_basic_suggestions(
        self,
        test_results: List[TestResult],
        lint_errors: List[LintError]
    ) -> List[str]:
        """Generate basic suggestions without LLM."""
        suggestions = []
        
        for t in test_results:
            if not t.passed:
                suggestions.append(f"Fix failing test: {t.test_name}")
        
        for e in lint_errors[:5]:
            suggestions.append(f"Fix {e.rule} in {e.file_path}:{e.line}")
        
        return suggestions
    
    def check_file(self, file_path: str) -> QAResult:
        """Run QA on a specific file."""
        return self.run(files_to_check=[file_path])
    
    def verify_changes(self) -> QAResult:
        """Verify recently applied changes."""
        self.log("Verifying recent changes...")
        
        if self.shared:
            changes = self.shared.get_code_changes()
            files = [c.file_path for c in changes]
            return self.run(files_to_check=files)
        
        return self.run()
