
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict

# ==========================================
# 1. EMPLOYEE DATA
# ==========================================

employees = [
    "E01", "E02", "E03", "E04", "E05",
    "E06", "E07", "E08", "E09", "E10"
]

days = ["Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"]

shifts = {
    "Morning": {"start": "06:00", "hours": 8},
    "Evening": {"start": "14:00", "hours": 8},
    "Night":   {"start": "22:00", "hours": 8}
}

# Required employees per shift
requirements = {
    "Morning": 3,
    "Evening": 2,
    "Night": 2
}

# Maximum weekly working hours
MAX_HOURS = 40

# Employee availability: 1 = available, 0 = unavailable
availability = {
    emp: {day: 1 for day in days}
    for emp in employees
}

# Example unavailable days
availability["E01"]["Monday"] = 0
availability["E03"]["Wednesday"] = 0
availability["E05"]["Friday"] = 0
availability["E08"]["Sunday"] = 0

# ==========================================
# 2. CHROMOSOME REPRESENTATION
# ==========================================

# Each gene represents one required employee
# for a particular day and shift.

slots = []

for day in days:
    for shift, count in requirements.items():
        for position in range(count):
            slots.append((day, shift, position))

CHROMOSOME_LENGTH = len(slots)

# ==========================================
# 3. GENETIC ALGORITHM PARAMETERS
# ==========================================

POPULATION_SIZE = 100
GENERATIONS = 300
MUTATION_RATE = 0.05
CROSSOVER_RATE = 0.8
TOURNAMENT_SIZE = 3

# ==========================================
# 4. INITIAL POPULATION
# ==========================================

def create_chromosome():
    return [
        random.randrange(len(employees))
        for _ in range(CHROMOSOME_LENGTH)
    ]


def create_population():
    return [
        create_chromosome()
        for _ in range(POPULATION_SIZE)
    ]


# ==========================================
# 5. FITNESS FUNCTION
# ==========================================

def fitness(chromosome):

    penalty = 0

    employee_hours = defaultdict(int)
    employee_days = defaultdict(list)

    employee_assignments = defaultdict(list)

    # Collect assignments
    for i, gene in enumerate(chromosome):

        day, shift, position = slots[i]
        employee = employees[gene]

        employee_assignments[employee].append(
            (day, shift)
        )

        # Availability constraint
        if availability[employee][day] == 0:
            penalty += 100

        # Calculate working hours
        employee_hours[employee] += shifts[shift]["hours"]

        employee_days[employee].append(day)

    # --------------------------------------
    # Constraint 1: One shift per employee/day
    # --------------------------------------

    for employee, assignments in employee_assignments.items():

        assigned_days = [day for day, shift in assignments]

        duplicates = len(assigned_days) - len(set(assigned_days))

        penalty += duplicates * 100

    # --------------------------------------
    # Constraint 2: Maximum weekly hours
    # --------------------------------------

    for employee, hours in employee_hours.items():

        if hours > MAX_HOURS:
            penalty += (hours - MAX_HOURS) * 20

    # --------------------------------------
    # Constraint 3: Consecutive workdays
    # --------------------------------------

    for employee, assigned in employee_days.items():

        worked = set(assigned)

        for i in range(len(days) - 1):

            if days[i] in worked and days[i + 1] in worked:
                # Small preference penalty, not a hard rule
                penalty += 2

    # --------------------------------------
    # Constraint 4: Shift preference
    # --------------------------------------

    # Example: employees prefer morning shifts.
    # This can be replaced with employee-specific preferences.

    for i, gene in enumerate(chromosome):

        day, shift, position = slots[i]

        if shift == "Night":
            penalty += 1

    return 1 / (1 + penalty)


# ==========================================
# 6. SELECTION - TOURNAMENT SELECTION
# ==========================================

def selection(population):

    candidates = random.sample(
        population,
        TOURNAMENT_SIZE
    )

    winner = max(candidates, key=fitness)

    return winner.copy()


# ==========================================
# 7. CROSSOVER
# ==========================================

def crossover(parent1, parent2):

    if random.random() > CROSSOVER_RATE:
        return parent1.copy(), parent2.copy()

    point = random.randint(1, CHROMOSOME_LENGTH - 1)

    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]

    return child1, child2


# ==========================================
# 8. MUTATION
# ==========================================

def mutation(chromosome):

    chromosome = chromosome.copy()

    for i in range(CHROMOSOME_LENGTH):

        if random.random() < MUTATION_RATE:

            chromosome[i] = random.randrange(
                len(employees)
            )

    return chromosome


# ==========================================
# 9. GENETIC ALGORITHM
# ==========================================

def genetic_algorithm():

    population = create_population()

    best_fitness_history = []

    best_chromosome = None
    best_fitness = 0

    for generation in range(GENERATIONS):

        population.sort(
            key=fitness,
            reverse=True
        )

        current_best = population[0]
        current_fitness = fitness(current_best)

        if current_fitness > best_fitness:

            best_fitness = current_fitness
            best_chromosome = current_best.copy()

        best_fitness_history.append(best_fitness)

        new_population = []

        # Elitism: retain best two solutions
        new_population.extend(
            [population[0].copy(), population[1].copy()]
        )

        while len(new_population) < POPULATION_SIZE:

            parent1 = selection(population)
            parent2 = selection(population)

            child1, child2 = crossover(parent1, parent2)

            child1 = mutation(child1)
            child2 = mutation(child2)

            new_population.append(child1)

            if len(new_population) < POPULATION_SIZE:
                new_population.append(child2)

        population = new_population

        if generation % 25 == 0:
            print(
                f"Generation: {generation}, "
                f"Best Fitness: {best_fitness:.6f}"
            )

    return best_chromosome, best_fitness_history


# ==========================================
# 10. GENERATE FINAL LABOUR SCHEDULE
# ==========================================

def generate_schedule(chromosome):

    schedule = []

    for i, gene in enumerate(chromosome):

        day, shift, position = slots[i]

        schedule.append({
            "Day": day,
            "Shift": shift,
            "Employee": employees[gene],
            "Start Time": shifts[shift]["start"],
            "Working Hours": shifts[shift]["hours"]
        })

    return pd.DataFrame(schedule)


# ==========================================
# 11. VALIDATE FINAL SCHEDULE
# ==========================================

def validate_schedule(schedule):

    errors = []

    # Check availability
    for _, row in schedule.iterrows():

        if availability[row["Employee"]][row["Day"]] == 0:

            errors.append(
                f'{row["Employee"]} unavailable on {row["Day"]}'
            )

    # Check duplicate shifts
    duplicates = schedule.duplicated(
        subset=["Day", "Employee"]
    )

    for _, row in schedule[duplicates].iterrows():

        errors.append(
            f'{row["Employee"]} has multiple shifts on {row["Day"]}'
        )

    # Check weekly working hours
    hours = schedule.groupby("Employee")["Working Hours"].sum()

    for employee, total in hours.items():

        if total > MAX_HOURS:

            errors.append(
                f"{employee} exceeds weekly limit: {total} hours"
            )

    return errors


# ==========================================
# 12. MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    random.seed(42)
    np.random.seed(42)

    best_solution, history = genetic_algorithm()

    final_schedule = generate_schedule(best_solution)

    print("\n========== OPTIMIZED LABOUR SCHEDULE ==========\n")

    print(
        final_schedule.sort_values(
            by=["Day", "Shift"]
        ).to_string(index=False)
    )

    # Save schedule
    final_schedule.to_csv(
        "optimized_labour_schedule.csv",
        index=False
    )

    # Validate
    errors = validate_schedule(final_schedule)

    print("\n========== VALIDATION RESULTS ==========")

    if errors:
        print("Schedule has constraint violations:")

        for error in errors:
            print("-", error)

    else:
        print("Schedule is feasible!")

    # Fitness graph
    plt.figure(figsize=(10, 5))

    plt.plot(history, color="blue")

    plt.title("Genetic Algorithm Convergence")
    plt.xlabel("Generation")
    plt.ylabel("Best Fitness")

    plt.grid(True)

    plt.savefig("ga_convergence.png")
    plt.show()
#Preeth Rai
#1WN24CS205