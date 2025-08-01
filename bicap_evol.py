import time
from multiprocessing import Pool
import copy
import random
import numpy as np
from bicap import *


class BicapEvolutionaryTrain:
    def __init__(self, Bags, Labels, Params):
        self.Bags = Bags 
        self.Labels = Labels
        self.Params = Params
        self.num_sources = self.Bags[0].shape[1]
        
        self.bicap_generator = BicapacityGenerator(self.num_sources)
        self.compute_filter_and_probs()


    def compute_filter_and_probs(self):
        self.filter = np.ones((2**self.num_sources, 2**self.num_sources))
        bicap = self.bicap_generator.random_init()
        for bag in self.Bags:
            choquet_integral(bag, bicap)

        self.filter = bicap.bicap_count.copy()
        self.filter[self.filter > 0] = 1
        self.filter[0,0] = 1
        self.filter[-1, 0] = 1
        self.filter[0, -1] = 1

        self.probs = bicap.bicap_count.copy()
        self.probs[0,0] = 0
        self.probs[-1,0] = 0
        self.probs[0, -1] = 0
        self.probs = self.probs / self.probs.sum()

    def objective(self, bicap):
        pos_bags = self.Bags[self.Labels == 1]
        neg_bags = self.Bags[self.Labels == 0]

        num_pos = pos_bags.shape[0]
        num_neg = neg_bags.shape[0]

        obj_neg = 0
        for a in range(num_neg):
            ci = choquet_integral(neg_bags[a], bicap)
            obj_neg += ((ci + 0) ** 2).max(axis=1)[0]
            #obj_neg += ((ci + 1) ** 2).max(axis=1)[0]

        obj_pos = 0
        for b in range(num_pos):
            ci = choquet_integral(pos_bags[b], bicap)
            obj_pos += ((1 - np.abs(ci)) ** 2).min(axis=1)[0]
            #obj_pos += ((ci - 1) ** 2).min(axis=1)[0]

        return obj_neg + obj_pos

    def new_bicap(self, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        return self.bicap_generator.random_init(filter = self.filter)

    def small_mutation(self, bicap, seed = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        
        bicap_mutated = copy.deepcopy(bicap)
        probs_flat = self.probs.flatten()
        select = np.random.multinomial(1, probs_flat, size=1)
        
        ind = np.argmax(select)
        row_size = 2**self.num_sources 
        row = ind // row_size
        col = ind % row_size 

        pair = bicap.ind_to_subset_pair(row, col)

        lb = self.bicap_generator.lower_bounds.at(pair[0], pair[1])
        ub = self.bicap_generator.upper_bounds.at(pair[0], pair[1])
        min_upper = 1.0
        for u in ub:
            if bicap.at(u[0], u[1]) < min_upper:
                min_upper = bicap.at(u[0], u[1])
        max_lower = -1.0
        for l in lb:
            if bicap.at(l[0], l[1]) > max_lower:
                max_lower = bicap.at(l[0], l[1])

        # UNIFORM 
        val = random.uniform(max_lower, min_upper)

        bicap_mutated.at(pair[0], pair[1], set=val)
        return bicap_mutated

    def large_mutation(self, bicap, seed = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        return self.bicap_generator.random_init(filter = self.filter)

    def mutate(self, bicap, seed = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        z = random.uniform(0, 1)
        if z < self.Params["eta"]:
            return self.small_mutation(bicap, seed)
        else:
            return self.large_mutation(bicap, seed)

    def optimize(self, verbosity=1):
        print("PARAMS: ", self.Params)
        out_dict = dict(self.Params)
        start_time = time.perf_counter()
        with Pool(self.Params["pop_size"]) as p:
            seeds = np.random.randint(0, 2**32-1, size=self.Params["pop_size"])
            bicap_pop = p.map(self.new_bicap, seeds)
            obj_pop = p.map(self.objective, bicap_pop)

            obj_best = min(obj_pop)
            bicap_best = copy.deepcopy(bicap_pop[np.argmin(obj_pop)])
            
            end_iter = 0
            for i in range(self.Params["max_iter"]):
                end_iter = i
                if verbosity > -1:
                    if i % verbosity == 0:
                        print("IT=", i)
                
                seeds = np.random.randint(0, 2**32-1, size=self.Params["pop_size"])
                bicap_child_pop = p.starmap(self.mutate, zip(bicap_pop, seeds))
                child_obj = p.map(self.objective, bicap_child_pop)

                #elitism
                #keep top 25%
                #sample bottom by multimonial with objective func odds
                full_pop = bicap_pop + bicap_child_pop
                full_obj = obj_pop + child_obj
                obj_np = np.array(full_obj)
                obj_sort_ind = np.argsort(obj_np)
                ind_25 = int(len(obj_sort_ind)*0.25)
                top_25_ind = obj_sort_ind[:ind_25]
                bottom_75_ind = obj_sort_ind[ind_25:]
                bottom_75_obj = obj_np[bottom_75_ind]
                probs = bottom_75_obj / bottom_75_obj.sum()
                selected_bottom = np.random.choice(bottom_75_ind, size=self.Params["pop_size"]//2, replace=False, p=probs)

                bicap_pop = [full_pop[i] for i in top_25_ind]
                bicap_pop += [full_pop[i] for i in selected_bottom]
                obj_pop = [full_obj[i] for i in top_25_ind]
                obj_pop += [full_obj[i] for i in selected_bottom]

                obj_best_new = min(full_obj)
                obj_dist = abs(obj_best_new - obj_best)
                if obj_best_new < obj_best:
                    print("FOUND IMPROVED BICAPACITY")
                    obj_best = obj_best_new
                    bicap_best = copy.deepcopy(full_pop[np.argmin(full_obj)])

                if obj_dist != 0 and obj_dist <= self.Params["fitness_thresh"]:
                    print("REACHED STOPPING CRITERIA")
                    break
             
            end_time = time.perf_counter()
            elapsed = end_time - start_time

            out_dict["best_obj"] = obj_best
            out_dict["iter_count"] = end_iter
            out_dict["elapsed"] = f"{elapsed:.6f} seconds"
            return bicap_best, out_dict 


