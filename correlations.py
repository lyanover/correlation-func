from astropy.io import fits
from astropy.table import Table

def read_catalog(fits_fn):
    with fits.open(fits_fn) as hdul:
        data_hdu = hdul[1]
        data = Table(data_hdu.data)        
        header = data_hdu.header 
    return data, header

tbl, hdr = read_catalog("/global/cfs/projectdirs/desi/mocks/cai/abacus_HF/DR2_v1.0/AbacusSummit_base_c000_ph000/Boxes/LRG/abacus_HF_LRG_0p500_DR2_v1.0_AbacusSummit_base_c000_ph000_clustering.dat.fits")

# import statements
import numpy as np
import math
import matplotlib.pyplot as plt

# Code for calculating distances
def find_distance(galaxy1, galaxy2):
    dx = galaxy2['X']-galaxy1['X']
    dy = galaxy2['Y']-galaxy1['Y']
    dz = galaxy2['Z']-galaxy1['Z']
    distance = (dx**2 + dy**2 + dz**2)**0.5
    return distance

# Code for calculating modified distances
def find_mod_distance(galaxy1, galaxy2, x_add, y_add, z_add):
    dx = (galaxy2['X']+x_add)-galaxy1['X']
    dy = (galaxy2['Y']+y_add)-galaxy1['Y']
    dz = (galaxy2['Z']+z_add)-galaxy1['Z']
    distance = (dx**2 + dy**2 + dz**2)**0.5
    return distance

# Add i, j, k columns for which "neighbourhood" the galaxy is in
grid_size = 100

tbl.add_column((tbl["X"]+1000)//grid_size, name="i")
tbl.add_column((tbl["Y"]+1000)//grid_size, name="j")
tbl.add_column((tbl["Z"]+1000)//grid_size, name="k")

# Code for correlation function for a subset of galaxies
upper_limit = 200
lower_limit = 0

# Create the subset that obeys the limits
subset = tbl[(tbl['X'] < upper_limit) & (tbl['X'] > lower_limit) & 
             (tbl['Y'] < upper_limit) & (tbl['Y'] > lower_limit) & 
             (tbl['Z'] < upper_limit) & (tbl['Z'] > lower_limit)]

N = len(subset)

# Starting arrays
frequencies = np.zeros(grid_size)
distances = np.arange(grid_size)

completed = []  # Keep track of which cells have been completed to avoid double counting

print(frequencies)

def process_cell(cell, start, end, N): # Only use on immediate cell, need a different code for neighbours
    if end <= N or end//1000 == N/1000:
        for n1 in range(start, end):
            for n2 in range(n1+1, end):
                distance = find_distance(cell[n1], cell[n2])
                if(distance < grid_size):
                    frequencies[math.floor(distance)] += 1 # Count up the pairs
                    if math.floor(distance) == 0:
                        print(distance)

def process_neighbour_cell(galaxy, cell, start, end, N, x_add, y_add, z_add): # Code for processing a galaxy with the neighbouring blocks
    if end <= N or end//1000 == N/1000:
        for n in range(start, end):
            distance = find_mod_distance(galaxy, cell[n], x_add, y_add, z_add)
            if(distance < grid_size):
                frequencies[math.floor(distance)] += 1 # Count up the pairs
                if math.floor(distance) == 0:
                    print(distance)

for galaxy_i in range(int(min(subset['i'])), int(max(subset['i']))+1):
    for galaxy_j in range(int(min(subset['j'])), int(max(subset['j']))+1):
        for galaxy_k in range(int(min(subset['k'])), int(max(subset['k']))+1):
            print(f"Processing cell ({galaxy_i}, {galaxy_j}, {galaxy_k})")
            # Define the local grid as one with all the same i, j, k
            local_cell = subset[(subset['i'] == galaxy_i) & 
                                (subset['j'] == galaxy_j) & 
                                (subset['k'] == galaxy_k)]
            local_N = len(local_cell) # How many galaxies are in this grid
            inc = local_N//10 # increments for parallelizing
            print(f"Number of galaxies in cell: {local_N}")
            process_cell(local_cell, 0, inc, local_N)
            process_cell(local_cell, inc+1, 2*inc, local_N)
            process_cell(local_cell, 2*inc+1, 3*inc, local_N)
            process_cell(local_cell, 3*inc+1, 4*inc, local_N)
            process_cell(local_cell, 4*inc+1, 5*inc, local_N)
            process_cell(local_cell, 5*inc+1, 6*inc, local_N)
            process_cell(local_cell, 6*inc+1, 7*inc, local_N)
            process_cell(local_cell, 7*inc+1, 8*inc, local_N)
            process_cell(local_cell, 8*inc+1, 9*inc, local_N)
            process_cell(local_cell, 9*inc+1, local_N, local_N)
            # Check neighbouring cells
            for di in [-1, 0, 1]:
                i_add = 0
                if (galaxy_i + di) < min(subset['i']):
                    i_add = 200*(max(subset['i'])-galaxy_i)
                    di = max(subset['i'])-1
                if (galaxy_i + di) > max(subset['i']):
                    i_add = -200*(galaxy_i-min(subset['i']))
                    di = min(subset['i'])-1
                for dj in [-1, 0, 1]:
                    j_add = 0
                    if (galaxy_j + dj) < min(subset['j']):
                        j_add = 200*(max(subset['j'])-galaxy_j)
                        dj = max(subset['j'])-1
                    if (galaxy_j + dj) > max(subset['j']):
                        j_add = -200*(galaxy_j-min(subset['j']))
                        dj = min(subset['j'])-1
                    for dk in [-1, 0, 1]:
                        k_add = 0
                        if (galaxy_k + dk) < min(subset['k']):
                            k_add = 200*(max(subset['k'])-galaxy_k)
                            dk = max(subset['k'])-1
                        if (galaxy_k + dk) > max(subset['k']):
                            k_add = -200*(galaxy_k-min(subset['k']))
                            dk = min(subset['k'])-1
                        if not((di == 0 and dj == 0 and dk == 0) or ([galaxy_i + di, galaxy_j + dj, galaxy_k + dk] in completed)):
                            # Skip the local cell and already completed cells
                            next_door = subset[(subset['i'] == galaxy_i + di) & 
                                               (subset['j'] == galaxy_j + dj) & 
                                               (subset['k'] == galaxy_k + dk)]
                            next_door_N = len(next_door)
                            next_inc = next_door_N//10 # Define another increment for parallelizing
                            if next_door_N != 0:
                                for gal in local_cell: # Do this for EVERY GALAXY
                                    process_neighbour_cell(gal, next_door, 0, next_inc, next_door_N, i_add, j_add, k_add)
                                    process_neighbour_cell(gal, next_door, next_inc+1, 2*next_inc, next_door_N, i_add, j_add, k_add)
                                    process_neighbour_cell(gal, next_door, 2*next_inc+1, 3*next_inc, next_door_N, i_add, j_add, k_add)
                                    process_neighbour_cell(gal, next_door, 3*next_inc+1, 4*next_inc, next_door_N, i_add, j_add, k_add)
                                    process_neighbour_cell(gal, next_door, 4*next_inc+1, 5*next_inc, next_door_N, i_add, j_add, k_add)
                                    process_neighbour_cell(gal, next_door, 5*next_inc+1, 6*next_inc, next_door_N, i_add, j_add, k_add)
                                    process_neighbour_cell(gal, next_door, 6*next_inc+1, 7*next_inc, next_door_N, i_add, j_add, k_add)
                                    process_neighbour_cell(gal, next_door, 7*next_inc+1, 8*next_inc, next_door_N, i_add, j_add, k_add)
                                    process_neighbour_cell(gal, next_door, 8*next_inc+1, 9*next_inc, next_door_N, i_add, j_add, k_add)
                                    process_neighbour_cell(gal, next_door, 9*next_inc+1, next_door_N, next_door_N, i_add, j_add, k_add)
            print(f"Processed all neighbours")
            completed.append([galaxy_i, galaxy_j, galaxy_k])

# Code for completing overdensity correction and creating histogram
volume = (4*math.pi)/3*grid_size**3
density = sum(frequencies)/volume # Number of galaxies per unit volume

randoms = 4/3*np.pi*((distances)**3-(distances-1)**3)*density # Expected number of galaxies within distance

correlation = frequencies / randoms - 1
plt.bar(distances, correlation)
plt.savefig("correlation.jpg")
plt.close()

plt.bar(distances, frequencies)
plt.savefig("frequencies.jpg")
plt.close()

plt.bar(distances, randoms)
plt.savefig("randoms.jpg")
plt.close()

# trying to fix my randoms AGAIN

# Code for completing overdensity correction and creating histogram
#volume = (4*math.pi)/3*grid_size**3 # Volume of the sphere
#density = sum(frequencies)/volume # Number of galaxy pairs per unit volume

# Random distribution
# rand_N = 2
#for i in range(0, rand_N):
    #if i == 0:
        #rand = sorted(np.random.uniform(0, grid_size, grid_size))
    #else:
        #rand = rand + sorted(np.random.uniform(0, grid_size, grid_size))
#rand = rand/rand_N

#rand = np.array(sorted(np.random.uniform(0, grid_size, grid_size)))
#rand = np.arange(0,100) # fake random
#shell = 4/3*np.pi*((rand+1)**3-(rand)**3) # Volume in the shell
#expected_pairs = shell*density # Number of pairs in the shell

#new_frequencies = frequencies/sum(frequencies)
#randoms = expected_pairs/sum(frequencies)

#new_correlation = new_frequencies/randoms - 1
#plt.plot(distances[5:100], new_correlation[5:100])
#plt.plot(distances, new_correlation)
#print(new_correlation[3:100])