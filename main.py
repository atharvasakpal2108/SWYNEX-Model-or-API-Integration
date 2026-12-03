"""SWYNEX Task 2: professional terminal-based model integration prototype."""
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt, FloatPrompt
from model import train_and_evaluate, predict

console = Console()

def header():
    console.print(Panel.fit(
        "[bold cyan]SWYNEX | STUDENT PERFORMANCE AI[/bold cyan]\n"
        "[white]Task 2 — Model Integration Prototype[/white]",
        border_style="cyan", padding=(1, 4)))

def show_metrics(m):
    table = Table(title="Model Evaluation", border_style="blue")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Training records", str(m["train_size"]))
    table.add_row("Testing records", str(m["test_size"]))
    table.add_row("Test accuracy", f'{m["accuracy"]:.2%}')
    console.print(table)
    console.print(Panel(m["report"], title="Classification Report", border_style="blue"))
    cm = Table(title="Confusion Matrix", border_style="blue")
    cm.add_column("Actual / Predicted")
    cm.add_column("Good", justify="right")
    cm.add_column("Needs Improvement", justify="right")
    cm.add_row("Good", str(m["matrix"][0][0]), str(m["matrix"][0][1]))
    cm.add_row("Needs Improvement", str(m["matrix"][1][0]), str(m["matrix"][1][1]))
    console.print(cm)

def ask_number(label, low, high):
    while True:
        value = FloatPrompt.ask(label)
        if low <= value <= high:
            return value
        console.print(f"[red]Please enter a value from {low} to {high}.[/red]")

def main():
    header()
    console.print("[cyan]Training model and evaluating held-out test data...[/cyan]")
    try:
        model, metrics = train_and_evaluate()
    except Exception as exc:
        console.print(f"[bold red]Model setup failed:[/bold red] {exc}")
        console.print("Check that dataset.csv is beside main.py.")
        return
    console.print("[bold green]Model trained successfully.[/bold green]")
    show_metrics(metrics)

    while True:
        console.print("\n[bold cyan]MAIN MENU[/bold cyan]")
        console.print(" [1] Predict student performance")
        console.print(" [2] View model evaluation")
        console.print(" [3] Exit")
        choice = Prompt.ask("Choose an option", choices=["1", "2", "3"], default="1")
        if choice == "1":
            console.print(Panel("[bold]Enter Student Details[/bold]", border_style="cyan"))
            hours = ask_number("Daily study hours (0–24)", 0, 24)
            attendance = ask_number("Attendance percentage (0–100)", 0, 100)
            marks = ask_number("Previous exam marks (0–100)", 0, 100)
            label, probability = predict(model, hours, attendance, marks)
            style = "green" if label == "Good" else "yellow"
            result = Table(show_header=False, box=None)
            result.add_row("Predicted category", f"[bold {style}]{label}[/]")
            result.add_row("Model probability for predicted category", f"{probability:.1%}")
            result.add_row("Study hours", f"{hours:g}")
            result.add_row("Attendance", f"{attendance:g}%")
            result.add_row("Previous marks", f"{marks:g}/100")
            console.print(Panel(result, title="Prediction Result", border_style=style))
            console.print("[dim]Educational demo using synthetic data only; not an academic assessment.[/dim]")
        elif choice == "2":
            show_metrics(metrics)
        else:
            console.print(Panel("Thank you for using the SWYNEX AI prototype!", border_style="cyan"))
            break

if __name__ == "__main__":
    main()
