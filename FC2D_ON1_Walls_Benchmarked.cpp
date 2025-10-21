/******************************************************************************************************
*
* @file    main.cpp
* @author  Julius Mbaziira <j.mbaziira@gmail.com>
* @brief   Model for the educational 2-D Discrete Particle Method Linked List (DPM-LL) demonstrator.
*
*******************************************************************************************************/
//-----------------------------------------------------------------------------------
/**************************************************************************************
* FREE-COOLING GRANULAR GAS — SIMULATION OVERVIEW
*
* Physical picture
* ----------------
*   - A dilute assembly of identical discs (2-D analogue of spheres) moves inside a box.
*   - Particles collide inelastically via a linear spring + dashpot contact:
*         F_n = k * delta  +  gam * v_rel_n
*     where  delta > 0 only when discs overlap.
*   - After each collision part of the kinetic energy is dissipated;
*     granular temperature  T_g(t)  therefore decays with time ("free cooling").
*
* Classic Haff law (rough guide)
* ------------------------------
*     T_g(t)  ~=  T_g(0) / ( 1 + t / tau_H )^2
*     tau_H   =  ( 2 * d ) / ( z * ( 1 - e^2 ) )        [Haff 1983]
*   Symbols:
*       d  : disc diameter            ( = 2 * radius )
*       e  : normal restitution coef. (linked to k and gam)
*       z  : average collision rate per particle
*
* How the code realises this
* --------------------------
*   - No energy is injected (gravity may be zero, walls are elastic).
*   - Dashpot term  gam * v_rel_n  removes energy during impacts.
*   - Solver records kinetic energy; Haff-like decay is written to
*     the CSV file  simulation_energy.csv .
*
* User "knobs"
* ------------
*   N, radius, density, k, gam, dt, domainSize, tMax   (see parameter list below).
*
* References
* ----------
*   P. K. Haff, "Grain flow as a fluid-mechanical phenomenon",
*   Journal of Fluid Mechanics, 134, 401-430 (1983).
**************************************************************************************/
//-----------------------------------------------------------------------------------
/********************************************************************************************
 * THE 2-D DISCRETE PARTICLE METHOD  Linked List (DPM-LL) DEMO
 *
 * Particle model
 * --------------
 *   - Discs with identical radius  =  radius
 *   - Mass m = rho * pi * R^2     (rho = density, pi = 3.14159…)
 *
 * Contact model
 * -------------
 *   Normal spring–dashpot
 *       F_n = k * delta  +  gam * v_rel_n
 *   where
 *       delta      = (R_1 + R_2) – |r_1 – r_2|            (overlap)
 *       v_rel_n    = (v_1 – v_2) dot n                    (normal relative vel.)
 *
 * Integrator
 * ----------
 *   Velocity-Verlet, implemented inside DPM::solve().
 *
 * Units
 * -----
 *   SI everywhere (m, kg, s).  In 2-D the “volume” is an area, so mass = rho * area.
 *
 * Main knobs (control parameters)
 * --------------------------------
 *   N          number of discs
 *   radius     particle radius
 *   density    material density (kg * m^-2 in 2-D analogue)
 *   k          spring stiffness (N * m^-1)
 *   gam        dashpot coeff.   (N * s * m^-1)
 *   dt         time step (s)
 *
 * Domain
 * ------
 *   Rectangular:  domainSize = { xmin, ymin, xmax, ymax }
 *   Four flat walls at those bounds, normals point *into* the domain.
 ********************************************************************************************/

#include <chrono>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <random>
#include <cmath>   
#include <array> 

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

 // Function to write formatted results
void writeFormattedResults(
	const std::vector<int>& particleCounts,
	const std::vector<double>& domainSizes,
	const std::vector<std::string>& codeletNomenclature,
	const std::vector<std::vector<double>>& codeletTimes,
	const std::string& filename) {

	std::ofstream out(filename);
	if (!out.is_open()) {
		std::cerr << "Failed to open '" << filename << "' for writing.\n";
		return;
	}
	// Separator
	out << std::string(5 + 50 + 15 * particleCounts.size(), '-') << '\n';
	// Header
	out << "\n                                              Nomenclature and computational runtime for DPM subroutines with PBCs\n\n";
	// Separator
	out << std::string(5 + 50 + 15 * particleCounts.size(), '-') << '\n';
	// Np line
	out << "                                            Np=";
	for (const auto& count : particleCounts) {
		out << std::setw(15) << count;
	}
	out << '\n';

	// L line
	out << "                                             L=";
	for (const auto& size : domainSizes) {
		out << std::setw(15) << std::fixed << std::setprecision(5) << size;
	}
	out << "\n";
	// Separator
	out << std::string(5 + 50 + 15 * particleCounts.size(), '-') << '\n';
	// Column titles for codelets
	out << std::left << std::setw(5) << "#"
		<< std::left << std::setw(50) << "Subroutine";

	for (size_t i = 0; i < particleCounts.size(); ++i) {
		out << std::left << std::setw(15) << "Time (s)";
	}
	out << '\n';

	// Separator
	out << std::string(5 + 50 + 15 * particleCounts.size(), '-') << '\n';

	// Timing data
	for (size_t i = 0; i < codeletNomenclature.size(); ++i) {
		out << std::left << std::setw(5) << std::to_string(i + 1)
			<< std::left << std::setw(50) << codeletNomenclature[i];

		for (size_t j = 0; j < particleCounts.size(); ++j) {
			out << std::left << std::setw(15) << codeletTimes[j][i];
		}
		out << '\n';
	}

	// Separator
	out << std::string(5 + 50 + 15 * particleCounts.size(), '-') << '\n';

	// Total CPU time row
	out << std::left << std::setw(5) << ""
		<< std::left << std::setw(50) << "Total CPU time";

	for (size_t j = 0; j < particleCounts.size(); ++j) {
		double total = 0;
		for (size_t i = 0; i < codeletNomenclature.size(); ++i) {
			total += codeletTimes[j][i];
		}
		out << std::left << std::setw(15) << total;
	}
	out << '\n';

	// Separator
	out << std::string(5 + 50 + 15 * particleCounts.size(), '-') << '\n';

	out.close();
}


// Define a Timer struct to encapsulate the timing mechanism
struct Timer {
	std::chrono::high_resolution_clock::time_point start_time;

	void start() {
		start_time = std::chrono::high_resolution_clock::now();
	}

	double elapsed() {
		return std::chrono::duration<double>(
			std::chrono::high_resolution_clock::now() - start_time
		).count();
	}
};

// Defines a 2d vector, and a few operators on it
struct Vec2D {
	std::array<double, 2> c; // the two vector coordinates

	// Returns either constant value or l-value
	const double operator [] (int idx) const { return c[idx]; }
	double& operator[] (int idx) { return c[idx]; }

	// Adds another vector
	Vec2D operator+(const Vec2D& a) const { return { c[0] + a[0], c[1] + a[1] }; }

	// Subtracts another vector
	Vec2D operator-(const Vec2D& a) const { return { c[0] - a[0], c[1] - a[1] }; }

	// dot product with another vector
	double operator*(const Vec2D& a) const { return c[0] * a[0] + c[1] * a[1]; }

	// get the square of the Euclidean length
	static double lengthSquared(const Vec2D& c)
	{
		return c[0] * c[0] + c[1] * c[1];
	}

	// get the Euclidean length
	static double length(const Vec2D& c) { return sqrt(lengthSquared(c)); }

	// Divides by a scalar
	Vec2D operator/(const double a) const { return { c[0] / a, c[1] / a }; }

	// Multiplies by a scalar
	Vec2D operator*(const double a) const { return { c[0] * a, c[1] * a }; }

	// adds one vector onto another
	Vec2D& operator+=(const Vec2D& a)
	{
		c[0] += a[0]; c[1] += a[1]; return *this;
	}

	// subtracts one vector from another
	Vec2D& operator-=(const Vec2D& a)
	{
		c[0] -= a[0]; c[1] -= a[1]; return *this;
	}

	// writes the contents of a vector to a stream (for output) 
	friend std::ostream& operator<<(std::ostream& os, const Vec2D& a)
	{
		os << a[0] << ' ' << a[1]; return os;
	}

	// reads the contents of a vector from a stream (for input) 
	friend std::istream& operator>>(std::istream& is, Vec2D& a)
	{
		is >> a[0] >> a[1]; return is;
	}
};

/* Flat wall derivation (definition/declarations of the wall properties) */
struct Wall {
	Vec2D n; // Normal pointing into the wall
	Vec2D P0; // Point on the wall
};

/* Spherical particle derivation (definition/declarations of the particle properties) */
struct Particle { // Properties of a spherical particle
	double a; // Radius
	double m; // Mass
	Vec2D r;  // Position
	Vec2D v;  // Velocity
	Vec2D f;  // Force
};

/* Derivation of the DPM/DEM solver (definition/declarations of the Discrete Particle Method in 2D) */
// This includes the definitions of Particle, Wall, and DPM solver
struct DPM {
	/* Global parameters */
	double dt; // Time step
	double tMax; // Final time
	double k; // Stiffness 
	double gam; // Dissipation coefficient
	unsigned int saveCount = 10; // Number of timestep between saves
	std::vector<Particle> particles; // Vector of particles
	std::vector<Wall> walls; // Vector of walls
	Vec2D gravity;
	std::array<double, 4> domainSize;  // Domain boundary limits [xmin, ymin, xmax, ymax]
	// Particular to the free cooling model
	double initialDissipation;
	double finalDissipation;
	double dissipationSwitchTime;
	std::vector<std::vector<int>> cells; // A two-level structure Cell-Based system for spatial partitioning
	int numCellsX, numCellsY;
	double cellSize;


	// Cumulative timings for each subroutine
	// double cumulativeTimeInitializeCells = 0.0;
	// double cumulativeTimeAssignParticles = 0.0;
	double cumulativeTimePreTimeLoopInitialization = 0.0;
	double cumulativeTimeAssignParticles = 0.0;
	double cumulativeTimeComputePPForces = 0.0;
	double cumulativeTimeComputeWPForces = 0.0;
	double cumulativeTimeVelocityVerlet1 = 0.0;
	double cumulativeTimeVelocityVerlet2 = 0.0;
	double cumulativeTimeResetForces = 0.0;
	double cumulativeTimeComputeExternalForces = 0.0;
	double cumulativeTimeOutputData = 0.0;

	// Timers
	//Timer timer_initialize_cells;
	//Timer timer_assign_particles_to_cells;
	Timer timer_preTimeLoop_initialization;
	Timer timer_assign_particles_to_cells;
	Timer timer_compute_pp_forces;
	Timer timer_compute_wp_forces;
	Timer timer_reset_forces;
	Timer timer_compute_external_forces;
	Timer timer_output_data;
	Timer timer_VelocityVerlet1;
	Timer timer_VelocityVerlet2;

	// Stores all dpmTimings
	std::vector<double> dpmTimings;

	// Additional methods like solve(), computeParticleWallForces(), etc.
	/* Solve contains the time stepping algorithm and the output routines */
	void solve() {
		/* Initialise time ticker t, and counter/ofstream for data output */
		timer_preTimeLoop_initialization.start();
		double t = 0;
		unsigned int counter = 0;
		// Particular for the free cooling model
		gam = initialDissipation;
		dissipationSwitchTime = 4e4 * dt;
		//... (Other parameters)
		std::ofstream energyFile("simulation_" + std::to_string(particles.size()) + "_energy.csv");
		energyFile << "Time,TotalKineticEnergy\n";
		//std::ofstream file("data");
		// Write initial time to terminal
		std::cout << "t=" << t << std::endl;
		double totalKE = computeTotalKineticEnergy(particles);
		energyFile << t << ',' << totalKE << '\n';
		std::string csvFilename = "particles_" + std::to_string(particles.size()) + "_data_" + std::to_string(t / 100) + ".csv";
		outputCSVForParaview(csvFilename, particles, int(t / dt));


		// Start timers for one-time operations before the loop
		// Initialization of cells: Ensure cells are initialized based on the latest particle data
		// timer_initialize_cells.start();
		initializeCells();
		//cumulativeTimeInitializeCells += timer_initialize_cells.elapsed();

		// Initially assign particles to their respective cells
		//timer_assign_particles_to_cells.start();
		assignParticlesToCells();
		//cumulativeTimeAssignParticles += timer_assign_particles_to_cells.elapsed();
		cumulativeTimePreTimeLoopInitialization += timer_preTimeLoop_initialization.elapsed();

		while (t < tMax) {
			// Check if it's time to switch the dissipation value
			if (t >= dissipationSwitchTime) {
				gam = finalDissipation;
			}

			// Initial half-step velocity update
			timer_VelocityVerlet1.start();
			velocityVerletUpdate1();
			cumulativeTimeVelocityVerlet1 += timer_VelocityVerlet1.elapsed();

			// Apply boundary conditions
			//timer_apply_periodic_boundaries.start();
			//applyPeriodicBoundaries(particles, domainSize); // or applyPeriodicBoundaries
			//cumulativeTimeApplyPeriodicBoundaries += timer_apply_periodic_boundaries.elapsed();

			// Reassign particles to cells after updating positions
			timer_assign_particles_to_cells.start();
			assignParticlesToCells();
			cumulativeTimeAssignParticles += timer_assign_particles_to_cells.elapsed();

			// Reset forces
			timer_reset_forces.start();
			resetForces();
			cumulativeTimeResetForces += timer_reset_forces.elapsed();

			/* Compute the gravitational body  force for all particles */
			timer_compute_external_forces.start();
			computeExternalForces();
			cumulativeTimeComputeExternalForces += timer_compute_external_forces.elapsed();

			// Compute forces between particles
			// applyForces(particles, k, gam);
			// Use Linked cells
			timer_compute_pp_forces.start();
			computeParticleParticleForces();
			cumulativeTimeComputePPForces += timer_compute_pp_forces.elapsed();

			// Compute forces from walls
			timer_compute_wp_forces.start();
			computeParticleWallForces(particles, walls, k, gam);
			cumulativeTimeComputeWPForces += timer_compute_wp_forces.elapsed();

			// Second half-step velocity update
			timer_VelocityVerlet2.start();
			velocityVerletUpdate2();
			cumulativeTimeVelocityVerlet2 += timer_VelocityVerlet2.elapsed();

			// Update time
			t += dt;
			/* Write output file in the .data format every 10th time step */
			// Write global parameters (time, number of particles, domain size)
			timer_output_data.start();
			if (++counter >= saveCount) {
				// Reset the counter, write time to terminal
				counter = 0;
				std::cout << "t=" << t << std::endl;

				totalKE = computeTotalKineticEnergy(particles);
				energyFile << t << ',' << totalKE << '\n';

				std::string csvFilename = "particles_" + std::to_string(particles.size()) + "_data_" + std::to_string(t / 100) + ".csv";
				outputCSVForParaview(csvFilename, particles, int(t / dt));

			}
			cumulativeTimeOutputData += timer_output_data.elapsed();


		} // End time loop

		// Now write dpmTimings to a file or further process them
		getTimingResults();
		//std::cout << "cumulativeTimePreTimeLoopInitialization =" << cumulativeTimePreTimeLoopInitialization << std::endl;
		//std::cout << "cumulativeTimeOutputData =" << cumulativeTimeOutputData << std::endl;
		//file.close();
		energyFile.close();

	} // End solve



	// Writes timing results after the simulation
	void getTimingResults() {
		// Now we push back the accumulated times into the dpmTimings vector
		//dpmTimings.push_back(cumulativeTimeInitializeCells);
		//dpmTimings.push_back(cumulativeTimeAssignParticles);

		dpmTimings.push_back(cumulativeTimePreTimeLoopInitialization);
		dpmTimings.push_back(cumulativeTimeVelocityVerlet1);
		dpmTimings.push_back(cumulativeTimeAssignParticles);
		dpmTimings.push_back(cumulativeTimeResetForces);
		dpmTimings.push_back(cumulativeTimeComputeExternalForces);
		dpmTimings.push_back(cumulativeTimeComputePPForces);
		dpmTimings.push_back(cumulativeTimeComputeWPForces);
		dpmTimings.push_back(cumulativeTimeVelocityVerlet2);
		dpmTimings.push_back(cumulativeTimeOutputData);

		//...
	}

	// Initial half-step velocity update
	void velocityVerletUpdate1() {
		// Initial half-step velocity update
		for (auto& p : particles) {
			p.v += (p.f / p.m) * (0.5 * dt);
		}

		// Full step for positions
		for (auto& p : particles) {
			p.r += p.v * dt;
		}
	}

	// Second half-step velocity update
	void velocityVerletUpdate2() {
		// Second half-step velocity update
		for (auto& p : particles) {
			p.v += (p.f / p.m) * (0.5 * dt);
		}
	}


	// Additional initialization for cells
	// Initialization of Cells
	void initializeCells() {
		double maxRadius = 0.0;
		for (const auto& p : particles) {
			if (p.a > maxRadius) {
				maxRadius = p.a;  // Find the maximum radius
			}
		}

		cellSize = 2 * maxRadius;  // Ensure cell size is at least twice the maximum radius
		numCellsX = static_cast<int>(std::ceil((domainSize[2] - domainSize[0]) / cellSize));
		numCellsY = static_cast<int>(std::ceil((domainSize[3] - domainSize[1]) / cellSize));

		cells.resize(numCellsX * numCellsY);  // Flattening cells into a single vector
		for (int i = 0; i < numCellsX * numCellsY; ++i) {
			cells[i].clear();  // Ensuring all cells are initially empty
		}
	}

	// Assign particles to cells
	void assignParticlesToCells() {
		for (auto& cell : cells) {
			cell.clear();
		}

		for (size_t i = 0; i < particles.size(); ++i) {
			int cellX = std::min(std::max(static_cast<int>((particles[i].r[0] - domainSize[0]) / cellSize), 0), numCellsX - 1);
			int cellY = std::min(std::max(static_cast<int>((particles[i].r[1] - domainSize[1]) / cellSize), 0), numCellsY - 1);
			cells[cellX * numCellsY + cellY].push_back(i);
		}
	}

	// Resets particle forces
	void resetForces() {
		for (Particle& p : particles) {
			p.f = { 0, 0 };
		}
	}

	// Compute forces
	void computeExternalForces() {
		// Reset forces to only gravity
		for (auto& p : particles) {
			p.f = gravity * p.m;
		}
	}

	// Compute Particle - Wall Forces
	// This function calculates the forces exerted by walls on particles when there is an overlap, 
	// incorporating both the elastic and damping components of the force.
	void computeParticleWallForces(std::vector<Particle>& particles, const std::vector<Wall>& walls, double k, double gam) {
		for (auto& p : particles) {
			for (const auto& w : walls) {
				Vec2D r_to_wall = w.P0 - p.r;
				double dist_to_wall = r_to_wall * w.n;// dot(r_to_wall, w.n);
				double overlap = std::max(0.0, p.a - dist_to_wall);

				if (overlap > 0) {
					double v_rel_n = -(p.v * w.n); //-dot(p.v, w.n);
					double forceMagnitude = k * overlap - gam * v_rel_n;
					Vec2D force = w.n * forceMagnitude * (-1);
					p.f += force;
				}
			}
		}
	}

	// Compute Particle-Particle Forces
	void computeParticleParticleForces() {
		// Reset forces to only gravity
		for (auto& p : particles) {
			p.f = gravity * p.m;
		}

		// Process each cell in the grid
		for (int i = 0; i < numCellsX; ++i) {
			for (int j = 0; j < numCellsY; ++j) {
				int index = i * numCellsY + j;
				std::vector<int>& currentCell = cells[index];

				// Process interactions within the same cell
				for (size_t idx1 = 0; idx1 < currentCell.size(); ++idx1) {
					for (size_t idx2 = idx1 + 1; idx2 < currentCell.size(); ++idx2) {
						Particle& p1 = particles[currentCell[idx1]];
						Particle& p2 = particles[currentCell[idx2]];
						applyCellForces(p1, p2);
					}
				}

				// Process interactions with adjacent cells
				// Right cell
				if (i + 1 < numCellsX) {
					interactWithAdjacentCell(currentCell, cells[(i + 1) * numCellsY + j]);
				}
				// Bottom cell
				if (j + 1 < numCellsY) {
					interactWithAdjacentCell(currentCell, cells[i * numCellsY + (j + 1)]);
				}
				// Bottom-right cell
				if (i + 1 < numCellsX && j + 1 < numCellsY) {
					interactWithAdjacentCell(currentCell, cells[(i + 1) * numCellsY + (j + 1)]);
				}
				// Top-right cell (Diagonal top-right)
				/*if (i + 1 < numCellsX && j - 1 >= 0) {
					interactWithAdjacentCell(currentCell, cells[(i + 1) * numCellsY + (j - 1)]);
				}*/
				// Bottom-left cell (Diagonal bottom-left)
				if (i - 1 >= 0 && j + 1 < numCellsY) {
					interactWithAdjacentCell(currentCell, cells[(i - 1) * numCellsY + (j + 1)]);
				}
			}
		}
	}

	// Helper function to handle interactions between particles in two different cells
	void interactWithAdjacentCell(const std::vector<int>& cellA, const std::vector<int>& cellB) {
		for (int idxA : cellA) {
			for (int idxB : cellB) {
				Particle& p1 = particles[idxA];
				Particle& p2 = particles[idxB];
				applyCellForces(p1, p2);
			}
		}
	}

	// Function to apply forces based on cell data
	void applyCellForces(Particle& p1, Particle& p2) {
		Vec2D branchVector = p1.r - p2.r;
		double distanceSquared = branchVector * branchVector;
		double equilibriumDistance = p1.a + p2.a;
		if (equilibriumDistance * equilibriumDistance > distanceSquared) {
			double distance = std::sqrt(distanceSquared);
			double overlap = equilibriumDistance - distance;
			Vec2D normal = branchVector / distance;
			double vreln = (p1.v - p2.v) * normal;
			double normalForce = k * overlap - gam * vreln;

			Vec2D force = normal * normalForce;
			p1.f += force;
			p2.f -= force;
		}
	}



	// Apply Forces Between Particles
	// This function calculates the interaction forces between all pairs of particles, 
	// similar to a simple spring - damper model where forces are computed based on the overlap 
	// and relative velocity.

	void applyForces(std::vector<Particle>& particles, double k, double gam) {
		for (size_t i = 0; i < particles.size(); ++i) {
			for (size_t j = i + 1; j < particles.size(); ++j) {
				Particle& p1 = particles[i];
				Particle& p2 = particles[j];

				Vec2D branchVector = p1.r - p2.r;
				double distanceSquared = (branchVector * branchVector); // dot(branchVector, branchVector);
				double equilibriumDistance = p1.a + p2.a;

				if (equilibriumDistance * equilibriumDistance > distanceSquared) {
					double distance = std::sqrt(distanceSquared);
					double overlap = equilibriumDistance - distance;
					Vec2D normal = branchVector / distance;
					double vreln = (p1.v - p2.v) * normal; //  dot(p1.v - p2.v, normal);
					double normalForce = k * overlap - gam * vreln;

					Vec2D force = normal * normalForce;
					p1.f += force;
					p2.f -= force;
				}
			}
		}
	}

	void applyPeriodicBoundaries(std::vector<Particle>& particles, const std::array<double, 4>& domain) {
		// domain is defined as [xmin, ymin, xmax, ymax]
		for (auto& p : particles) {
			// For the x-coordinate
			p.r[0] = domain[0] + std::fmod(p.r[0] - domain[0], domain[2] - domain[0]);
			if (p.r[0] < domain[0]) {
				p.r[0] += domain[2] - domain[0];
			}

			// For the y-coordinate
			p.r[1] = domain[1] + std::fmod(p.r[1] - domain[1], domain[3] - domain[1]);
			if (p.r[1] < domain[1]) {
				p.r[1] += domain[3] - domain[1];
			}
		}
	}


	// Function to compute total kinetic energy
	double computeTotalKineticEnergy(const std::vector<Particle>& particles) {
		double totalKE = 0.0;
		for (const auto& p : particles) {
			double speedSquared = p.v[0] * p.v[0] + p.v[1] * p.v[1];
			totalKE += 0.5 * p.m * speedSquared;
		}
		return totalKE;
	}

	// Function to output data in CSV format for Paraview
	void outputCSVForParaview(const std::string& filename, const std::vector<Particle>& particles, int timestep) {
		std::ofstream outFile(filename);
		if (!outFile.is_open()) {
			std::cerr << "Failed to open " << filename << " for writing.\n";
			return;
		}

		outFile << "ParticleID,X,Y,Z,VelocityX,VelocityY,VelocityZ,Radius,TimeStep\n";
		int i = 0;
		for (const auto& p : particles) {
			outFile << i++ << ',' << p.r[0] << ',' << p.r[1] << ",0,"
				<< p.v[0] << ',' << p.v[1] << ",0,"
				<< p.a << ',' << timestep << '\n';
		}
	}



};


void adjustCoMVelocity(std::vector<Particle>& particles) {
	Vec2D momentum;
	double totalMass = 0.0;

	// Calculate total momentum and mass
	for (const auto& p : particles) {
		momentum[0] += p.v[0] * p.m;
		momentum[1] += p.v[1] * p.m;
		totalMass += p.m;
	}

	// Calculate the CoM velocity
	Vec2D comVelocity;
	if (totalMass != 0.0) {
		comVelocity[0] = momentum[0] / totalMass;
		comVelocity[1] = momentum[1] / totalMass;
	}

	// Subtract the CoM velocity from each particle's velocity
	for (auto& p : particles) {
		p.v[0] -= comVelocity[0];
		p.v[1] -= comVelocity[1];
	}
}

std::vector<Particle> readInitialPositions(const std::string& filename, std::vector<Particle>& particles) {
	std::ifstream file(filename);
	std::string line;
	size_t index = 0;

	//while (std::getline(file, line)) {
	while (std::getline(file, line) && index < particles.size()) {
		std::istringstream iss(line);
		double x, y;
		if (iss >> x >> y) {
			particles[index].r = { x, y };
			index++;
		}
	}

	return particles;
}

std::vector<Particle> readInitialVelocities(const std::string& filename, std::vector<Particle>& particles) {
	std::ifstream file(filename);
	std::string line;
	size_t index = 0;

	while (std::getline(file, line) && index < particles.size()) {
		std::istringstream iss(line);
		double vx, vy;
		if (iss >> vx >> vy) {
			particles[index].v = { vx, vy };
			index++;
		}
	}

	return particles;
}


// Function to initialize particles
std::vector<Particle> initializeParticles(int N, double radius, const std::array<double, 4>& domainSize, double density) {
	std::vector<Particle> particles;
	particles.reserve(N);

	double particleVolume = M_PI * radius * radius;  // Area in 2D is used as 'volume'
	double particleMass = density * particleVolume;

	int N1 = std::ceil(std::sqrt(N));  // Calculate number of particles per row and column
	double dx = (domainSize[2] - domainSize[0]) / (N1 + 1);
	double dy = (domainSize[3] - domainSize[1]) / (N1 + 1);

	std::default_random_engine generator;
	std::uniform_real_distribution<double> distribution(-1.0, 1.0);  // Uniform distribution for random velocities

	for (int ix = 1; ix <= N1; ++ix) {
		for (int iy = 1; iy <= N1; ++iy) {
			if (particles.size() >= N) break;
			double x = domainSize[0] + ix * dx;
			double y = domainSize[1] + iy * dy;
			double vx = -0.2 * distribution(generator);  // Scale and center the distribution
			double vy = 0.2 * distribution(generator);

			Particle particle = { radius, particleMass, {x, y}, {vx, vy}, {0, 0} };  // Radius, Mass, Position, Velocity, Force
			//article particle = { radius, particleMass, {0, 0}, {0, 0}, {0, 0} };  // Radius, Mass, Position, Velocity, Force
			particles.push_back(particle);
		}
	}

	//std::string posFile = "InitialPositions.txt.txt";
	//std::string velFile = "InitialVelocities.txt.txt";

	//particles = readInitialPositions(posFile, particles);
	//particles = readInitialVelocities(velFile, particles);

	// Adjust the velocities so that the center of mass velocity is zero
	adjustCoMVelocity(particles);

	// Just for demonstration: print out the loaded data
	/*for (const auto& p : particles) {
		std::cout << "Position: (" << p.r[0] << ", " << p.r[1] << ")"
			<< " Velocity: (" << p.v[0] << ", " << p.v[1] << ")" << std::endl;
	}*/

	return particles;
}

// Function to define walls
std::vector<Wall> defineWalls(const std::array<double, 4>& domainSize) {
	std::vector<Wall> walls;

	// Define walls based on domain size: [xmin, ymin, xmax, ymax]
	walls.push_back({ { -1,  0 }, {domainSize[0], 0} });  // Left wall
	walls.push_back({ {  1,  0 }, {domainSize[2], 0} });  // Right wall
	walls.push_back({ {  0, -1 }, {0, domainSize[1]} });  // Bottom wall
	walls.push_back({ {  0,  1 }, {0, domainSize[3]} });  // Top wall

	return walls;
}

void launch_FC2D_ON1_simulation(const int& numberOfParticles, const double& L, std::vector<double>& simTimings) {
	// Define an instance of the DPM solver for the freeCooling model
	DPM FC2D_ON1_simulation;

	// Set global parameters
	FC2D_ON1_simulation.dt = 5e-5;
	FC2D_ON1_simulation.k = 1000;
	FC2D_ON1_simulation.initialDissipation = 0.0;
	FC2D_ON1_simulation.finalDissipation = 0.25;
	FC2D_ON1_simulation.tMax = 15.0;
	FC2D_ON1_simulation.gravity = { 0, 0 };
	FC2D_ON1_simulation.saveCount = 2000;
	int N = numberOfParticles;
	double radius = 0.0002;
	double density = 10000;
	FC2D_ON1_simulation.domainSize = { 0, 0, L, L };  // xmin, ymin, xmax, ymax
	FC2D_ON1_simulation.particles = initializeParticles(N, radius, FC2D_ON1_simulation.domainSize, density);
	FC2D_ON1_simulation.walls = defineWalls(FC2D_ON1_simulation.domainSize);

	// Run FC2D_ON2 dpm solver
	FC2D_ON1_simulation.solve();

	// Return timings
	simTimings = FC2D_ON1_simulation.dpmTimings;
}

// Main function that sets up the simulation
int main() {
	// Define simulation parameters
	std::string timingFilename = "performance_results_PBs.txt";
	std::vector<int> particleCounts = { 10000, 25000, 50000, 75000, 100000, 125000 };
	//std::vector<int> particleCounts = { 10000, 25000 };
	std::vector<double> simDomainSizes = { 0.07090, 0.11210, 0.15853, 0.19416, 0.22420, 0.25066 };
	//std::vector<double> simDomainSizes = { 0.07090, 0.11210 };
	std::vector<std::string> subroutineNomenclature = {
													"Pre-Time Loop Initialization",
													"Velocity Verlet - Update 1",
													"Assign Particles to Cells",
													"Reset Forces",
													"Compute External Forces",
													"Compute Particle-Particle Forces",
													"Compute Wall-Particle Forces",
													"Velocity Verlet - Update 2",
													"Output Data" };

	// Storage for all timing data
	std::vector<std::vector<double>> allTimings(particleCounts.size(), std::vector<double>(subroutineNomenclature.size()));
	std::vector<double> simTimings(subroutineNomenclature.size());
	// Launch FC2D_ON1_simulation
	for (size_t i = 0; i < particleCounts.size(); ++i) {
		Timer simulationRunTimer;
		simulationRunTimer.start();
		launch_FC2D_ON1_simulation(particleCounts[i], simDomainSizes[i], simTimings);
		allTimings[i] = simTimings;
		simTimings.clear();
		// Display completed simulation 
		std::cout << "==================================================================" << std::endl;
		std::cout << "Simulation Completed!!! " << std::endl;
		std::cout << "Particle Count, Np = " << particleCounts[i] << ".\t\t Domain Size, L = " << simDomainSizes[i] << "." << std::endl;
		std::cout << "Time Spent = " << simulationRunTimer.elapsed() << " secs." << std::endl;
		std::cout << "==================================================================" << std::endl;
	}

	// Write Formatted Results
	writeFormattedResults(particleCounts, simDomainSizes, subroutineNomenclature, allTimings, timingFilename);

	return 0;
}

