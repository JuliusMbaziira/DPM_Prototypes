/************************************************************************************
*
* @file    DPM.h
* @author  Julius Mbaziira <j.mbaziira@gmail.com>
* @brief   Educational 2-D Discrete Particle Method (DPM) demonstrator.
*
************************************************************************************/
//-----------------------------------------------------------------------------------
/********************************************************************************************
 * 2-D DISCRETE PARTICLE METHOD (DPM) DEMO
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


#pragma once
#include "Vec2D.h"
#include <vector>
#include <fstream>
#include <cmath>

/**********************************************************************************************
* @struct Wall
* @brief  Infinite, flat boundary used to confine particles.
*
* Each wall is defined with
*    'n'  – outward unit normal (points into the domain)
*    'P0' – anchor point lying on the wall plane
*********************************************************************************************/
struct Wall {
	Vec2D n; // Normal pointing into the wall
	Vec2D P0; // Point on the wall
};

/**********************************************************************************************
 * @struct Particle
 * @brief  Disc-shaped particle in 2-D.
 *
 * Members are intentionally public to keep the demo simple.
 *    'a' – radius (m)
 *    'm' – mass   (kg)
 *    'r' – centre position (m)
 *    'v' – translational velocity (m/s)
 *    'f' – accumulated force (N)
 ***********************************************************************************************/
struct Particle {
	// Properties of a spherical particle (Disc-shaped particle in 2-D)
	double a; // Radius
	double m; // Mass
	Vec2D r;  // Position
	Vec2D v;  // Velocity
	Vec2D f;  // Force
};

/************************************************************************************************* 
* Derivation of the DPM/DEM solver (definition/declarations of the Discrete Particle Method in 2D) 
*
* @struct DPM
* @brief  Minimal Discrete Particle Method solver (velocity–Verlet).
*
* Public fields are initialised by the caller before `solve()` is invoked;
* `solve()` then advances the system and writes CSV snapshots.
*
* @note  This header is for teaching/demo purposes; production software
*        should encapsulate data and expose an explicit API.
**************************************************************************************************/
struct DPM {
	/* Global simulation parameters */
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


	/*****************************************************************************
	 * solve()
	 * -------
	 * Velocity-Verlet time loop.
	 *
	 * Purpose
	 *   Integrate particle positions and velocities from t = 0 to tMax.
	 *
	 * Inputs  (must be set on the DPM instance before the call)
	 *   dt, tMax, k, gam, gravity, domainSize
	 *   particles[]  : positions, velocities, masses, radii
	 *   walls[]      : unit normals n, anchor points P0
	 *   saveCount    : output cadence (time steps)
	 *   initialDissipation, finalDissipation, dissipationSwitchTime
	 *
	 * Outputs 
	 *   • particles.r, v, f modified in-place every step
	 *   • simulation_energy.csv          time , total kinetic energy
	 *   • particle_data_<step>.csv       x,y,vx,vy,r  for each particle
	 *
	 * Algorithm
	 *   1. v += (f/m) * 0.5*dt    // half-kick
	 *   2. r += v * dt            // drift
	 *   3. f = gravity*m          // reset body force
	 *      + computeParticleParticleForces
	 *      + computeParticleWallForces
	 *   4. v += (f/m) * 0.5*dt    // half-kick
	 *   5. write csv every saveCount steps
	 ****************************************************************************/
	void solve() {
		/* Initialise time, and counter/ofstream for data output */
		double t = 0;
		unsigned int counter = 0;
		// Particular for the free cooling model
		gam = initialDissipation;
		dissipationSwitchTime = 4e3 * dt;
		// (File and data processing parameters)
		std::ofstream energyFile("simulation_energy.csv");
		energyFile << "Time,TotalKineticEnergy\n";
		//std::ofstream file("data");
		// Write initial time to terminal
		std::cout << "t=" << t << std::endl;
		double totalKE = computeTotalKineticEnergy(particles);
		energyFile << t << ',' << totalKE << '\n';
		std::string csvFilename = "particle_data_" + std::to_string(t) + ".csv";
		outputCSVForParaview(csvFilename, particles, int(t / dt));

		while (t < tMax) {
			// Check if it's time to switch the dissipation value
			if (t >= dissipationSwitchTime) {
				gam = finalDissipation;
			}

			// Initial half-step velocity update
			for (auto& p : particles) {
				p.v += (p.f / p.m) * (0.5 * dt);
			}

			// Full step for positions
			for (auto& p : particles) {
				p.r += p.v * dt;
			}

			// Apply boundary conditions
			// applyPeriodicBoundaries(particles, domainSize); // or applyPeriodicBoundaries

			// Reset forces
			for (Particle& p : particles) {
				p.f = { 0, 0 };
			}

			/* Compute the gravitational body  force for all particles */
			for (Particle& p : particles) {
				p.f = gravity * p.m;
			}

			// Compute forces between particles
			computeParticleParticleForces(particles, k, gam);

			// Compute forces from walls
			computeParticleWallForces(particles, walls, k, gam);

			// Second half-step velocity update
			for (auto& p : particles) {
				p.v += (p.f / p.m) * (0.5 * dt);
			}

			/* Write output file in the .data format every 10th time step */
			// Write global parameters (time, number of particles, domain size)
			t += dt;
			if (++counter >= saveCount) {
				// Reset the counter, write time to terminal
				counter = 0;
				std::cout << "t=" << t << std::endl;

				totalKE = computeTotalKineticEnergy(particles);
				energyFile << t << ',' << totalKE << '\n';

				std::string csvFilename = "particle_data_" + std::to_string(t / 100) + ".csv";
				outputCSVForParaview(csvFilename, particles, int(t / dt));

			}

		} // End time loop
		//file.close();
		energyFile.close();
	} // End solve

	 /*****************************************************************************
	   * computeParticleWallForces( ps , ws , k , gam )
	   * ----------------------------------------------
	   * Linear spring-dashpot contact between a disc and a flat wall.
	   *
	   * Inputs
	   *   ps : particle array (r , v , a set)
	   *   ws : wall array     (unit normal n , anchor point P0)
	   *   k  : spring stiffness
	   *   gam: dash-pot coefficient
	   *
	   * Output
	   *   Adds wall reaction forces to ps[i].f
	   *
	   * Per particle / wall
	   *   r_to_w  = P0 - p.r
	   *   dist    = r_to_w dot n
	   *   overlap = max( 0 , p.a - dist )
	   *   if overlap == 0  -> continue
	   *   v_rel_n = - ( p.v dot n )
	   *   F_n     = k * overlap - gam * v_rel_n
	   *   p.f    += n * ( -F_n )   // pushes particle back into domain
	   ****************************************************************************/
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


	/*****************************************************************************
	 * computeParticleParticleForces( ps , k , gam )
	 * ---------------------------------------------
	 * O(N^2) loop over unordered pairs using iterators p (outer) and q = p+1.
	 *
	 * Inputs
	 *   ps   : std::vector<Particle>&  (r , v , a already set)
	 *   k    : spring stiffness (N m^-1)
	 *   gam  : dash-pot coefficient  (N s m^-1)
	 *
	 * Output
	 *   ps[i].f updated by equal & opposite normal forces.
	 *
	 * Formulas
	 *   branchVector = p.r - q.r
	 *   dist2        = branchVector dot branchVector
	 *   eqDist       = p.a + q.a
	 *   if dist2 >= eqDist^2  ->  return  // no overlap
	 *   dist         = sqrt(dist2)
	 *   delta        = eqDist - dist
	 *   normal       = branchVector / dist
	 *   v_rel_n      = ( q.v - p.v ) dot normal
	 *   F_n          = k * delta + gam * v_rel_n
	 *   force_vec    = normal * F_n
	 *   p.f += force_vec
	 *   q.f -= force_vec   // reaction not computed (FW-1)
	 ****************************************************************************/
	void computeParticleParticleForces(std::vector<Particle>& particles,
		double k, double gam)
	{
		for (auto p = particles.begin(); p != particles.end(); ++p)
		{
			for (auto q = particles.begin(); q != particles.end(); ++q)
			{
				if (p == q) continue; // skip self-interaction


				Vec2D  branchVector = p->r - q->r;
				double distanceSquared = branchVector * branchVector;
				double equilibriumDist = p->a + q->a;              // R1 + R2

				if (distanceSquared >= equilibriumDist * equilibriumDist)
					continue;                                       // no overlap

				double distance = std::sqrt(distanceSquared);
				double overlap = equilibriumDist - distance;
				Vec2D  normal = branchVector / distance;        // unit normal
				double vreln = (q->v - p->v) * normal;         // normal rel-vel
				double normalForce = k * overlap + gam * vreln;     // spring + dashpot

				Vec2D force = normal * normalForce;
				p->f += force;    // action
				//q->f -= force;    // reaction not computed (FW-1)
			}
		}
	}

	/*****************************************************************************
	 * applyPeriodicBoundaries( ps , box )
	 * -----------------------------------
	 * Wrap positions into a rectangular domain (flat torus).
	 *
	 * Inputs
	 *   ps  : particle array (r updated)
	 *   box : { xmin , ymin , xmax , ymax }
	 *
	 * Effect
	 *   For each coordinate:
	 *       r = xmin + fmod( r - xmin , L ) ; if r < xmin then r += L ;
	 *   where L = xmax - xmin  (similarly for y)
	 *
	 * No velocities or forces are changed.
	 ****************************************************************************/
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


	/*****************************************************************************
	 * computeTotalKineticEnergy( ps )
	 * -------------------------------
	 * Returns scalar kinetic energy  KE = sum_i 0.5 * m_i * |v_i|^2 .
	 *
	 * Input : particle array (m , v)
	 * Output: double totalKE  (J)
	 ****************************************************************************/
	double computeTotalKineticEnergy(const std::vector<Particle>& particles) {
		double totalKE = 0.0;
		for (const auto& p : particles) {
			double speedSquared = p.v[0] * p.v[0] + p.v[1] * p.v[1];
			totalKE += 0.5 * p.m * speedSquared;
		}
		return totalKE;
	}

	/*****************************************************************************
	  * outputCSVForParaview( file , ps , step )
	  * ----------------------------------------
	  * Write a CSV snapshot readable by Paraview or a spreadsheet.
	  *
	  * Columns
	  *   ParticleID , X , Y , Z=0 , VX , VY , VZ=0 , Radius , TimeStep
	  *
	  * Inputs
	  *   file : output filename
	  *   ps   : particle array (r , v , a)
	  *   step : integer time-step index
	  *
	  * No return value.
	  ****************************************************************************/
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
















