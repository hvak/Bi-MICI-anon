import numpy as np
from datetime import datetime
import random
from utils import *

def choquet_integral(data, bicap):
    M, N = data.shape

    abs_data = np.abs(data)
    ind_sort = np.argsort(abs_data, axis=1)

    abs_data_sort = np.sort(abs_data, axis=1)
    diff_data = abs_data_sort.copy()
    diff_data[:, 1:] -= diff_data[:, :-1]

    data_sort = np.zeros_like(data)
    for r in range(data_sort.shape[0]):
        data_sort[r] = data[r][ind_sort[r]]

    ci = np.zeros((M, 1))
    for m in range(M):
        N_plus = ind_sort[m][data_sort[m] >= 0]
        N_minus = ind_sort[m][data_sort[m] < 0]
        for n in range(N):
            C = ind_sort[m, n:]

            N_plus_int_C = list(set(N_plus.tolist()) & set(C.tolist()))
            N_plus_int_C.sort()

            N_minus_int_C = list(set(N_minus.tolist()) & set(C.tolist()))
            N_minus_int_C.sort()

            ci[m, 0] += (
                    diff_data[m, n] * bicap.at(N_plus_int_C, N_minus_int_C, store_count=True)
                    )
    return ci

class Bicapacity:
    def __init__(self, N, loadfile=None):
        self.N = N
        self.subsets = generate_subsets(N)
        self.subset_pairs = subset_pairs([i for i in range(N)])
        
        self.data = np.empty((2**N, 2**N))
        self.data[:, :] = np.nan
        self.bicap_count = np.zeros_like(self.data)

        #subset to index for faster lookup
        self.subset_to_ind = {}
        for i in range(len(self.subsets)):
            self.subset_to_ind[str(self.subsets[i])] = i
        
        #check to make sure it element can be set
        self.subset_pair_check = {}
        for pair in self.subset_pairs:
            self.subset_pair_check[str(pair)] = True

        if loadfile != None:
            self.load(loadfile)
    
    def ind_to_subset_pair(self, i, j):
        return (self.subsets[i], self.subsets[j])

    def subset_pair_to_ind(self, s1, s2):
        return (self.subset_to_ind[str(s1)], self.subset_to_ind[str(s2)])

    def at(self, s1, s2, set=None, store_count=False):
        if str((s1,s2)) not in self.subset_pair_check:
            raise Exception(f"Invalid bi-capacity subset pair {(s1,s2)}")
       
        ind1 = self.subset_to_ind[str(s1)]
        ind2 = self.subset_to_ind[str(s2)]
        
        if set is not None:
            self.data[ind1][ind2] = set
        
        if store_count:
            self.bicap_count[ind1][ind2] += 1
        
        return self.data[ind1][ind2]

    def load(self, filename):
        if not os.path.exists(filename):
            raise Exception("Invalid filepath for bicapacity loading")
        self.data = np.load(filename)
        print(f"Loaded bicapacity: {filename}")

    def save(self, filename=None):
        if filename == None:
            now = datetime.now()
            filename = now.strftime("bicap_%Y%m%d_%H%M%S.npy")
        np.save(filename, self.data)
        print(f"Saved bicapacity: {filename}")

    #def verify_monotonicity(self):
    #    for pair1 in self.subset_pairs:
    #        for pair2 in self.subset_pairs:
    #            if pair1 != pair2:
    #                C, D = pair1
    #                E, F = pair2
    #                if is_subset_of(E, C) and is_subset_of(D, F):
    #                    val1 = self.at(C, D)
    #                    val2 = self.at(E, F)
    #                    if val1 != np.nan and val2 != np.nan:
    #                        if val1 < val2:
    #                            print(self)
    #                            print(f"{pair1}={val1} not >= {pair2}={val2}")
    #                            return False
    #    return True
   
    def __str__(self):
        np.set_printoptions(suppress=True)
        return np.array2string(self.data, precision=2)

class BicapacityGenerator:
    def __init__(self, N):
        self.num_sources = N
        self.subset_pairs = subset_pairs([i for i in range(self.num_sources)])
        self._compute_bounds()

    def random_init(self, filter=None):
        if filter is None:
            filter = np.ones((self.num_sources**2, self.num_sources**2))    

        bicap = Bicapacity(self.num_sources)
        full = [i for i in range(self.num_sources)]
        bicap.at([], full, set=-1.0)
        bicap.at(full, [], set=1.0)
        bicap.at([], [], set=0.0)

        queue = []
        queue.append(([],[]))

        set_pairs = []

        while len(queue) > 0:
            s1, s2 = queue.pop()
            set_pairs.append((s1, s2))
            
            ub = self.upper_bounds.at(s1, s2)
            lb = self.lower_bounds.at(s1, s2)

            if s1 == full and s2 == []:
                bicap.at(s1, s2, set=1.0)
            elif s1 == [] and s2 == full:
                bicap.at(s1, s2, set=-1.0) 
            elif s1 == [] and s2 == []:
                bicap.at(s1, s2, set=0.0) 
            else:
                min_upper = 1.0
                for u in ub:
                    i, j = bicap.subset_pair_to_ind(u[0], u[1])
                    if filter[i, j] and bicap.at(u[0], u[1]) < min_upper:
                        min_upper = bicap.at(u[0], u[1])
                max_lower = -1.0
                for l in lb:
                    i, j = bicap.subset_pair_to_ind(l[0], l[1])
                    if filter[i, j] and bicap.at(l[0], l[1]) > max_lower:
                        max_lower = bicap.at(l[0], l[1])

                val = random.uniform(max_lower, min_upper)
                bicap.at(s1, s2, set=val)

            coin = random.uniform(0, 1)
            if coin >= 0.5:
                for l in lb:
                    i, j = bicap.subset_pair_to_ind(l[0], l[1])
                    if filter[i, j] and l not in queue and l not in set_pairs:
                        queue.append(l)
                for u in ub:
                    i, j = bicap.subset_pair_to_ind(u[0], u[1])
                    if filter[i, j] and u not in queue and u not in set_pairs:
                        queue.append(u)
            else:
                for u in ub:
                    i, j = bicap.subset_pair_to_ind(u[0], u[1])
                    if filter[i, j] and u not in queue and u not in set_pairs:
                        queue.append(u)
                for l in lb:
                    i, j = bicap.subset_pair_to_ind(l[0], l[1])
                    if filter[i, j] and l not in queue and l not in set_pairs:
                        queue.append(l)
        return bicap 

    def _compute_bounds(self):
        self.lower_bounds = Bicapacity(self.num_sources)
        self.lower_bounds.data = self.lower_bounds.data.astype(object)
        self.upper_bounds = Bicapacity(self.num_sources)
        self.upper_bounds.data = self.upper_bounds.data.astype(object)

        for pair in self.subset_pairs:
            self.lower_bounds.at(pair[0], pair[1], set=[])
            self.upper_bounds.at(pair[0], pair[1], set=[])
        
        for p1 in self.subset_pairs:
            for p2 in self.subset_pairs:
                if p1 != p2:
                    C, D = p1
                    E, F = p2
                    if is_subset_of(E, C) and is_subset_of(D, F):
                        #C, D is upper bound of E, F
                        #E, F is lower bound of C, D
                        self.lower_bounds.at(C, D).append(p2)
                        self.upper_bounds.at(E, F).append(p1)



