/******************************************************************************************************
*
* @file    main.cpp
* @author  Julius Mbaziira <j.mbaziira@gmail.com>
* @brief   Model for the educational 3-D Discrete Particle Method Linked List (DPM-LL) demonstrator.
*
*******************************************************************************************************/
//-----------------------------------------------------------------------------------
/**************************************************************************************
* FREE-COOLING GRANULAR GAS — SIMULATION OVERVIEW
*
* Physical picture
* ----------------
*   - A dilute assembly of identical spheres moves inside a box.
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
*       d  : diameter            ( = 2 * radius )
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
 * THE 3-D DISCRETE PARTICLE METHOD  Linked List (DPM-LL) DEMO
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
 *   SI everywhere (m, kg, s).  In 3-D the mass = rho * volume.
 *
 * Main knobs (control parameters)
 * --------------------------------
 *   N          number of discs
 *   radius     particle radius
 *   density    material density (kg * m^-3 in 3-D analogue)
 *   k          spring stiffness (N * m^-1)
 *   gam        dashpot coeff.   (N * s * m^-1)
 *   dt         time step (s)
 *
 * Domain
 * ------
 *   Rectangular:  domainSize = { xmin, ymin, zmin, xmax, ymax, zmax }
 *   Six flat walls at those bounds, normals point *into* the domain.
 ********************************************************************************************/


#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <random>
#include <string>
#include <sstream>
#include <chrono>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

 // Neighbor offsets for cell interaction checks
const int neighborOffsets[13][3] = {
	{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {1, 0, 1}, {0, 1, 1},
	{-1, 1, 0}, {-1, 0, 1}, {0, -1, 1}, {1, 1, 1}, {-1, 1, 1}, {1, -1, 1}, {1, 1, -1}
};

// Particle structure
struct Particle {
	double m;  // mass
	double a;  // radius
	std::vector<double> r;  // position (x, y, z)
	std::vector<double> v;  // velocity (vx, vy, vz)
	std::vector<double> f;  // force (fx, fy, fz)

	Particle(double mass, double radius)
		: m(mass), a(radius), r(3, 0.0), v(3, 0.0), f(3, 0.0) {
	}
};

// Wall structure
struct Wall {
	std::vector<double> point;
	std::vector<double> normal;

	Wall(std::vector<double> pt, std::vector<double> nrm) : point(pt), normal(nrm) {}
};

// Helper functions
// Function to compute particle volume
double computeParticleVolume(double radius) {
	return (4.0 / 3.0) * M_PI * std::pow(radius, 3);
}

// Function to compute particle mass
double computeParticleMass(double density, double volume) {
	return density * volume;
}

// Function to initialize particles
std::vector<Particle> initializeParticles3D(int N, double radius, const std::vector<double>& domainSize,
	double density, double stiffness, double dissipation) {
	std::vector<Particle> particles;
	double particleVolume = computeParticleVolume(radius);
	double particleMass = computeParticleMass(density, particleVolume);

	int N1 = static_cast<int>(std::ceil(std::cbrt(N)));  // Number of particles along one dimension
	std::random_device rd;
	std::mt19937 gen(rd());
	std::uniform_real_distribution<> dis(-0.01, 0.01);

	for (int i = 0; i < N; ++i) {
		Particle p(particleMass, radius);

		int ix = i % N1;
		int iy = (i / N1) % N1;
		int iz = i / (N1 * N1);

		p.r[0] = domainSize[3] * (ix + 1) / (N1 + 1);
		p.r[1] = domainSize[4] * (iy + 1) / (N1 + 1);
		p.r[2] = domainSize[5] * (iz + 1) / (N1 + 1);

		p.v[0] = 100 * 50 * (0.02 * dis(gen));
		p.v[1] = 100 * 50 * (0.02 * dis(gen));
		p.v[2] = 100 * 50 * (0.02 * dis(gen));

		particles.push_back(p);
	}

	return particles;
}

// Function to adjust center of mass velocity to zero
void adjustCoMVelocity3D(std::vector<Particle>& particles) {
	std::vector<double> V_com(3, 0.0);
	double totalMass = 0.0;

	for (const auto& p : particles) {
		V_com[0] += p.v[0] * p.m;
		V_com[1] += p.v[1] * p.m;
		V_com[2] += p.v[2] * p.m;
		totalMass += p.m;
	}

	V_com[0] /= totalMass;
	V_com[1] /= totalMass;
	V_com[2] /= totalMass;

	for (auto& p : particles) {
		p.v[0] -= V_com[0];
		p.v[1] -= V_com[1];
		p.v[2] -= V_com[2];
	}
}

// Function to compute particle-particle forces
void computeParticleParticleForces3D(std::vector<Particle>& particles, int i, int j, double k, double gam) {
	std::vector<double> branchVector(3);
	branchVector[0] = particles[i].r[0] - particles[j].r[0];
	branchVector[1] = particles[i].r[1] - particles[j].r[1];
	branchVector[2] = particles[i].r[2] - particles[j].r[2];

	double distanceSquared = branchVector[0] * branchVector[0] +
		branchVector[1] * branchVector[1] +
		branchVector[2] * branchVector[2];
	double equilibriumDistance = particles[i].a + particles[j].a;

	if (equilibriumDistance * equilibriumDistance > distanceSquared) {
		double distance = std::sqrt(distanceSquared);
		double overlap = equilibriumDistance - distance;

		std::vector<double> normal(3);
		normal[0] = branchVector[0] / distance;
		normal[1] = branchVector[1] / distance;
		normal[2] = branchVector[2] / distance;

		double vreln = (particles[i].v[0] - particles[j].v[0]) * normal[0] +
			(particles[i].v[1] - particles[j].v[1]) * normal[1] +
			(particles[i].v[2] - particles[j].v[2]) * normal[2];

		double normalForce = k * overlap - gam * vreln;

		particles[i].f[0] += normal[0] * normalForce;
		particles[i].f[1] += normal[1] * normalForce;
		particles[i].f[2] += normal[2] * normalForce;

		particles[j].f[0] -= normal[0] * normalForce;
		particles[j].f[1] -= normal[1] * normalForce;
		particles[j].f[2] -= normal[2] * normalForce;
	}
}

// Function to compute particle-wall forces
void computeParticleWallForces3D(std::vector<Particle>& particles, const std::vector<Wall>& walls, double k, double gam) {
	for (auto& p : particles) {
		for (const auto& w : walls) {
			std::vector<double> r_to_wall(3);
			r_to_wall[0] = w.point[0] - p.r[0];
			r_to_wall[1] = w.point[1] - p.r[1];
			r_to_wall[2] = w.point[2] - p.r[2];

			double dist_to_wall = r_to_wall[0] * w.normal[0] +
				r_to_wall[1] * w.normal[1] +
				r_to_wall[2] * w.normal[2];
			double overlap = std::max(0.0, p.a - dist_to_wall);

			if (overlap > 0) {
				double v_rel_n = -((p.v[0] * w.normal[0]) +
					(p.v[1] * w.normal[1]) +
					(p.v[2] * w.normal[2]));

				double forceMagnitude = k * overlap - gam * v_rel_n;
				std::vector<double> force(3);
				force[0] = forceMagnitude * (-w.normal[0]);
				force[1] = forceMagnitude * (-w.normal[1]);
				force[2] = forceMagnitude * (-w.normal[2]);

				p.f[0] += force[0];
				p.f[1] += force[1];
				p.f[2] += force[2];
			}
		}
	}
}

// Function to compute total kinetic energy
double computeTotalKineticEnergy3D(const std::vector<Particle>& particles) {
	double totalKE = 0.0;
	for (const auto& p : particles) {
		double speedSquared = p.v[0] * p.v[0] + p.v[1] * p.v[1] + p.v[2] * p.v[2];
		totalKE += 0.5 * p.m * speedSquared;
	}
	return totalKE;
}

// Function to output data to CSV
void outputCSVForParaview(const std::string& filename, const std::vector<Particle>& particles, int timestep) {
	std::ofstream outFile(filename);
	if (!outFile.is_open()) {
		std::cerr << "Failed to open " << filename << " for writing.\n";
		return;
	}
	outFile << "ParticleID,X,Y,Z,VelocityX,VelocityY,VelocityZ,Radius,TimeStep\n";
	for (size_t i = 0; i < particles.size(); ++i) {
		outFile << i << "," << particles[i].r[0] << "," << particles[i].r[1] << "," << particles[i].r[2] << ","
			<< particles[i].v[0] << "," << particles[i].v[1] << "," << particles[i].v[2] << ","
			<< particles[i].a << "," << timestep << "\n";
	}
	outFile.close();
}

/* Derivation of the DPM/DEM solver (definition/declarations of the Discrete Particle Method in 3D) */
// This includes the definitions of Particles, Walls, and DPM solver
void DPM3D(const std::string& name, const std::vector<double>& domainSize, int saveCount, double dt, double tMax,
	double stiffness, double initialDissipation, double finalDissipation, const std::vector<double>& gravity,
	std::vector<Particle>& particles, const std::vector<Wall>& walls, double dissipationSwitchTime) {

	double Lx = domainSize[3], Ly = domainSize[4], Lz = domainSize[5];
	double cellSize = 2 * particles[0].a;  // Assuming all particles have the same radius
	int numCellsX = static_cast<int>(std::ceil(Lx / cellSize));
	int numCellsY = static_cast<int>(std::ceil(Ly / cellSize));
	int numCellsZ = static_cast<int>(std::ceil(Lz / cellSize));

	double gam = initialDissipation;

	std::ofstream energyFile(name + "_energy.csv");
	if (!energyFile.is_open()) {
		std::cerr << "Failed to open energy file for writing." << std::endl;
		return;
	}
	energyFile << "Time,TotalKineticEnergy\n";

	for (double t = 0.0; t < tMax; t += dt) {
		//std::cout << "Current time: " << t << std::endl;

		if (t > dissipationSwitchTime) {
			gam = finalDissipation;
		}

		// Velocity Verlet - Step 1: Update positions and velocities
		for (auto& p : particles) {
			p.v[0] += (p.f[0] / p.m) * (0.5 * dt);
			p.v[1] += (p.f[1] / p.m) * (0.5 * dt);
			p.v[2] += (p.f[2] / p.m) * (0.5 * dt);
			p.r[0] += p.v[0] * dt;
			p.r[1] += p.v[1] * dt;
			p.r[2] += p.v[2] * dt;
		}

		// Reset forces and apply gravity
		for (auto& p : particles) {
			p.f[0] = gravity[0] * p.m;
			p.f[1] = gravity[1] * p.m;
			p.f[2] = gravity[2] * p.m;
		}

		// Initialize cell-linked list
		std::vector<std::vector<std::vector<std::vector<int>>>> cells(
			numCellsX, std::vector<std::vector<std::vector<int>>>(
				numCellsY, std::vector<std::vector<int>>(numCellsZ)));

		// Assign particles to cells
		for (int i = 0; i < particles.size(); ++i) {
			int cellX = std::min(std::max(int(particles[i].r[0] / cellSize), 0), numCellsX - 1);
			int cellY = std::min(std::max(int(particles[i].r[1] / cellSize), 0), numCellsY - 1);
			int cellZ = std::min(std::max(int(particles[i].r[2] / cellSize), 0), numCellsZ - 1);
			cells[cellX][cellY][cellZ].push_back(i);
		}

		// Process each cell and its neighbors for particle interactions
		for (int cellX = 0; cellX < numCellsX; ++cellX) {
			for (int cellY = 0; cellY < numCellsY; ++cellY) {
				for (int cellZ = 0; cellZ < numCellsZ; ++cellZ) {
					// Self-cell interactions
					const auto& currentParticles = cells[cellX][cellY][cellZ];
					for (size_t iIdx = 0; iIdx < currentParticles.size(); ++iIdx) {
						for (size_t jIdx = iIdx + 1; jIdx < currentParticles.size(); ++jIdx) {
							computeParticleParticleForces3D(particles, currentParticles[iIdx], currentParticles[jIdx], stiffness, gam);
						}
					}

					// Interactions with neighboring cells
					for (const auto& offset : neighborOffsets) {
						int neighborX = cellX + offset[0];
						int neighborY = cellY + offset[1];
						int neighborZ = cellZ + offset[2];

						if (neighborX >= 0 && neighborX < numCellsX &&
							neighborY >= 0 && neighborY < numCellsY &&
							neighborZ >= 0 && neighborZ < numCellsZ) {

							const auto& neighborParticles = cells[neighborX][neighborY][neighborZ];
							for (const auto i : currentParticles) {
								for (const auto j : neighborParticles) {
									computeParticleParticleForces3D(particles, i, j, stiffness, gam);
								}
							}
						}
					}
				}
			}
		}

		// Particle-wall interactions
		computeParticleWallForces3D(particles, walls, stiffness, gam);

		// Velocity Verlet - Step 2: Update velocities
		for (auto& p : particles) {
			p.v[0] += (p.f[0] / p.m) * (0.5 * dt);
			p.v[1] += (p.f[1] / p.m) * (0.5 * dt);
			p.v[2] += (p.f[2] / p.m) * (0.5 * dt);
		}

		// Save kinetic energy data periodically
		if (static_cast<int>(t / dt) % saveCount == 0) {
			std::cout << "Current time: " << t << std::endl;
			double totalKE = computeTotalKineticEnergy3D(particles);
			energyFile << t << "," << totalKE << "\n";
			double rescaled_t = t / 100;
			outputCSVForParaview("particle_data_" + std::to_string(rescaled_t) + ".csv", particles, static_cast<int>(t / dt));
		}
	}
	energyFile.close();
}


// Main Simulation
int main() {

	// Start timer
	auto start = std::chrono::high_resolution_clock::now();

	// Simulation parameters
	int N = 5000;
	std::vector<double> domainSize = { 0.0, 0.0, 0.0, 0.0879, 0.0879, 0.0879 };
	double dt = 4.0787e-6;
	double tMax = 100.0; //10.0;
	int saveCount = 20000;
	double stiffness = 1e6;
	double initialDissipation = 0.0;
	double finalDissipation = 0.5;
	double density = 10000;
	double radius = 0.002;
	double dissipationSwitchTime = 4e5 * dt;

	// Gravity and particle initialization
	std::vector<double> gravity = { 0.0, 0.0, 0.0 };
	std::vector<Particle> particles = initializeParticles3D(N, radius, domainSize, density, stiffness, initialDissipation);
	adjustCoMVelocity3D(particles);

	// Define walls
	std::vector<Wall> walls = {
		Wall({0, 0, 0}, {-1, 0, 0}), Wall({domainSize[3], 0, 0}, {1, 0, 0}),
		Wall({0, 0, 0}, {0, -1, 0}), Wall({0, domainSize[4], 0}, {0, 1, 0}),
		Wall({0, 0, 0}, {0, 0, -1}), Wall({0, 0, domainSize[5]}, {0, 0, 1})
	};

	// Run simulation
	DPM3D("FC3D_dpm_simulation_demo", domainSize, saveCount, dt, tMax, stiffness,
		initialDissipation, finalDissipation, gravity, particles, walls, dissipationSwitchTime);

	// End timer
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> elapsed = end - start;

	// Output runtime
	std::cout << "Simulation runtime: " << elapsed.count() << " seconds" << std::endl;

	return 0;
}

